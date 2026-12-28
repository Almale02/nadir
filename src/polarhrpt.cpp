#include "polarhrpt.h"

#include <QDir>
#include <QImageWriter>
#include <QRegularExpression>
#include <QTimeZone>
#include <QSaveFile>
#include <QTextStream>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <functional>
#include <numeric>
#include <cstdlib>

namespace nadirstation::polar {
namespace {
constexpr double kTwoPi = 6.283185307179586;
constexpr double kPi = 3.141592653589793;

bool savePng(const QImage& image, const QString& path) {
    QImageWriter writer(path, "png");
    writer.setQuality(80);
    return writer.write(image);
}

// In-place radix-2 FFT (n a power of two).
void fft(std::vector<std::complex<double>>& a) {
    const std::size_t n = a.size();
    for (std::size_t i = 1, j = 0; i < n; ++i) {
        std::size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (std::size_t len = 2; len <= n; len <<= 1) {
        const double ang = -kTwoPi / double(len);
        const std::complex<double> wl(std::cos(ang), std::sin(ang));
        for (std::size_t i = 0; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            for (std::size_t k = 0; k < len / 2; ++k) {
                const auto u = a[i + k], v = a[i + k + len / 2] * w;
                a[i + k] = u + v;
                a[i + k + len / 2] = u - v;
                w *= wl;
            }
        }
    }
}

// Low/high percentile of a sample of values (every `step`-th, zeros skipped).
std::pair<double, double> percentiles(const std::vector<std::uint16_t>& v, std::size_t from, std::size_t to,
                                      double lo, double hi) {
    std::vector<std::uint32_t> hist(1024, 0);
    std::size_t n = 0;
    const std::size_t step = std::max<std::size_t>(1, (to - from) / 400000);
    for (std::size_t i = from; i < to; i += step) {
        if (v[i] == 0) continue;
        ++hist[std::min<std::size_t>(v[i], 1023)];
        ++n;
    }
    if (n == 0) return {0.0, 1023.0};
    auto at = [&](double q) {
        const std::size_t target = std::size_t(q * double(n));
        std::size_t acc = 0;
        for (int i = 0; i < 1024; ++i) { acc += hist[std::size_t(i)]; if (acc > target) return double(i); }
        return 1023.0;
    };
    double a = at(lo), b = at(hi);
    if (b <= a) b = a + 1.0;
    return {a, b};
}

QRgb ramp(const std::vector<std::pair<int, QColor>>& stops, int v) {
    for (std::size_t i = 1; i < stops.size(); ++i) {
        if (v <= stops[i].first) {
            const auto& a = stops[i - 1];
            const auto& b = stops[i];
            const double t = b.first == a.first ? 0.0 : double(v - a.first) / double(b.first - a.first);
            return qRgb(int(a.second.red() + t * (b.second.red() - a.second.red())),
                        int(a.second.green() + t * (b.second.green() - a.second.green())),
                        int(a.second.blue() + t * (b.second.blue() - a.second.blue())));
        }
    }
    return stops.back().second.rgb();
}
}  // namespace

// =============================================================================================
// VcidDemux
std::vector<Packet> VcidDemux::feed(const std::uint8_t* cadu) {
    std::vector<Packet> out;
    const std::uint32_t count = (std::uint32_t(cadu[6]) << 16) | (std::uint32_t(cadu[7]) << 8) | cadu[8];
    const bool continuous = haveCount_ && count == ((lastCount_ + 1) & 0xFFFFFFu);
    if (haveCount_ && !continuous) ++gaps_;
    haveCount_ = true;
    lastCount_ = count;
    const int fhp = ((cadu[off_ - 2] & 0x07) << 8) | cadu[off_ - 1];
    const std::uint8_t* data = cadu + off_;
    if (!continuous) { buf_.clear(); synced_ = false; }
    if (!synced_) {
        if (fhp == 2047 || fhp >= size_) return out;   // no packet starts here
        buf_.assign(data + fhp, data + size_);
        synced_ = true;
    } else {
        buf_.insert(buf_.end(), data, data + size_);
    }
    std::size_t at = 0;
    while (buf_.size() - at >= 6) {
        const std::size_t len = ((std::size_t(buf_[at + 4]) << 8) | buf_[at + 5]) + 7;
        if (buf_.size() - at < len) break;
        Packet p;
        p.apid = ((buf_[at] & 0x07) << 8) | buf_[at + 1];
        p.bytes.assign(buf_.begin() + long(at), buf_.begin() + long(at + len));
        if (p.apid != 2047) out.push_back(std::move(p));
        at += len;
    }
    buf_.erase(buf_.begin(), buf_.begin() + long(at));
    // A header that does not parse (length beyond any real packet) means we lost alignment.
    if (buf_.size() > 65536) { buf_.clear(); synced_ = false; }
    return out;
}

// =============================================================================================
// Imager
Imager::Imager(QString instrument, int width) : instrument_(std::move(instrument)), width_(width) {}

QStringList Imager::slotNames(const QString& instrument) {
    if (instrument == QLatin1String("AVHRR"))
        return {QStringLiteral("1"), QStringLiteral("2"), QStringLiteral("3A"), QStringLiteral("3B"),
                QStringLiteral("4"), QStringLiteral("5")};
    return {QStringLiteral("1"), QStringLiteral("2"), QStringLiteral("3"), QStringLiteral("4"),
            QStringLiteral("5"), QStringLiteral("6")};
}

void Imager::addLine(const std::array<const std::uint16_t*, 6>& channels, double unixTime) {
    std::lock_guard<std::mutex> lock(m_);
    appendLine(channels, unixTime);
}

void Imager::appendLine(const std::array<const std::uint16_t*, 6>& channels, double unixTime) {
    for (int c = 0; c < 6; ++c) {
        auto& d = data_[std::size_t(c)];
        const std::size_t at = d.size();
        d.resize(at + std::size_t(width_), 0);
        if (channels[std::size_t(c)]) {
            std::memcpy(d.data() + at, channels[std::size_t(c)], std::size_t(width_) * sizeof(std::uint16_t));
            ++present_[std::size_t(c)];
        }
    }
    times_.push_back(unixTime);
}

namespace {
constexpr std::array<int, 6> displaySlots{0, 1, 2, 3, 4, 5};

// Only change isolated outliers. Prefer a single low-confidence bit flip
// consistent with nearby counts. A median substitute is a display estimate.
int restorePixel(const std::uint16_t* p, int width, int weak, int span) {
    // At the noisy end of the pass, adjacent samples often have large bit
    // errors too. Use a wider reference only on affected rows.
    if (span) {
        std::array<int, 33> patch;
        int n = 0;
        for (int y = -1; y <= 1; ++y)
            for (int x = -span; x <= span; ++x) patch[n++] = p[y * width + x];
        std::nth_element(patch.begin(), patch.begin() + n / 2, patch.begin() + n);
        const int median = patch[n / 2];
        if (std::abs(*p - median) > 12 && (weak || std::abs(*p - median) > 64))
            return median;
    }
    if (!(weak & 0x3f8)) return *p;
    std::array<int, 8> near{p[-width-1], p[-width], p[-width+1], p[-1],
                            p[1], p[width-1], p[width], p[width+1]};
    std::sort(near.begin(), near.end());
    const int centre = (near[3] + near[4] + 1) / 2;
    const int tolerance = std::max(10, 2 * (near[5] - near[2]));
    if (std::abs(*p - centre) <= tolerance) return *p;
    int candidate = centre;
    int best = tolerance;
    for (int bit = 8; bit < 1024; bit <<= 1) {
        if (!(weak & bit)) continue;
        const int value = *p ^ bit;
        if (std::abs(value - centre) < best) {
            candidate = value;
            best = std::abs(value - centre);
        }
    }
    return candidate;
}
}

void Imager::addMeteorLine(const std::array<const std::uint16_t*, 6>& channels, double unixTime,
                           const std::array<std::vector<std::uint16_t>, 6>& weak, int syncErrors, bool gap,
                           const std::vector<CaduBitSpan>& lineCaduSpans,
                           const std::array<std::uint8_t, 50>& headerWeak) {
    std::lock_guard<std::mutex> lock(m_);
    appendLine(channels, unixTime);
    LineSpanRange range{caduSpans_.size(), std::uint32_t(lineCaduSpans.size()), 0};
    for (const auto& s : lineCaduSpans) range.totalBits += s.length;
    caduSpans_.insert(caduSpans_.end(), lineCaduSpans.begin(), lineCaduSpans.end());
    lineCaduSpans_.push_back(range);
    headerWeak_.push_back(headerWeak);
    const std::size_t rows = times_.size();
    int uncertain = 0, replaced = 0;
    for (std::size_t k = 0; k < displaySlots.size(); ++k) {
        const auto& src = data_[displaySlots[k]];
        auto& dst = cleaned_[k];
        dst.insert(dst.end(), src.end() - width_, src.end());
        for (const auto mask : weak[k]) uncertain += std::popcount(mask);
        // The newest row has no successor yet. Use a horizontal estimate
        // until the full neighbourhood becomes available, also at pass ends.
        const auto newest = (rows - 1) * width_;
        for (int x = 2; x < width_ - 2; ++x) {
            const auto i = newest + x;
            if (!(weak[k][x] & 0x3f8)) continue;
            const int span = std::min({x, width_ - x - 1, 5});
            std::array<int, 11> strip;
            std::copy_n(src.data() + i - span, 2 * span + 1, strip.data());
            std::nth_element(strip.begin(), strip.begin() + span, strip.begin() + 2 * span + 1);
            if (std::abs(int(src[i]) - strip[span]) > 14) dst[i] = std::uint16_t(strip[span]);
        }
        // Refine the previous row when the following row arrives. Never use
        // neighbours across a known break in the downlink.
        if (rows >= 3 && !gap && !quality_.back().gap) {
            const auto offset = (rows - 2) * width_;
            const double weakFraction = double(quality_.back().weakBits) / (60 * width_);
            const int span = weakFraction > 0.32 ? 5 : weakFraction > 0.26 ? 2 : 0;
            if (k == 0) quality_.back().replaced = 0;
            for (int x = 1; x < width_ - 1; ++x) {
                const auto i = offset + x;
                dst[i] = std::uint16_t(restorePixel(&src[i], width_, previousWeak_[k][x],
                                                   std::min({span, x, width_ - 1 - x})));
                if (dst[i] != src[i]) ++quality_.back().replaced;
            }
        }
        previousWeak_[k] = weak[k];
        for (int x = 0; x < width_; ++x)
            if (dst[newest + x] != src[newest + x]) ++replaced;
    }
    quality_.push_back({syncErrors, uncertain, replaced, gap});
}


const std::vector<std::uint16_t>& Imager::displayCounts(int slot) const {
    for (std::size_t k = 0; k < displaySlots.size(); ++k)
        if (displaySlots[k] == slot && cleaned_[k].size() == data_[slot].size()) return cleaned_[k];
    return data_[slot];
}

int Imager::lines() const {
    std::lock_guard<std::mutex> lock(m_);
    return int(times_.size());
}

bool Imager::slotPresent(int slot) const {
    std::lock_guard<std::mutex> lock(m_);
    // A slot counts when it was sent on a fair share of lines (AVHRR switches 3A / 3B).
    return slot >= 0 && slot < 6 && present_[std::size_t(slot)] > std::max<std::size_t>(10, times_.size() / 20);
}

std::vector<double> Imager::lineTimes() const {
    std::lock_guard<std::mutex> lock(m_);
    return times_;
}

std::vector<std::uint16_t> Imager::slotCounts(int slot) const {
    std::lock_guard<std::mutex> lock(m_);
    if (slot < 0 || slot >= 6) return {};
    std::vector<std::uint16_t> v = data_[std::size_t(slot)];
    v.resize(times_.size() * std::size_t(width_), 0);
    return v;
}

QDateTime Imager::firstTime() const {
    std::lock_guard<std::mutex> lock(m_);
    for (double t : times_)
        if (t > 1e9) return QDateTime::fromMSecsSinceEpoch(qint64(t * 1000.0), QTimeZone::utc());
    return {};
}

QImage Imager::preview(int maxLines, bool half, QString* what) const {
    std::lock_guard<std::mutex> lock(m_);
    const int total = int(times_.size());
    if (total == 0) return {};
    const int first = maxLines > 0 ? std::max(0, total - maxLines) : 0;
    const int rows = total - first;
    const int step = half ? 2 : 1;
    const int w = width_ / step, h = (rows + step - 1) / step;
    const std::size_t from = std::size_t(first) * std::size_t(width_), to = std::size_t(total) * std::size_t(width_);
    const auto& visible = displayCounts(0);
    const auto& nirCounts = displayCounts(1);
    const auto& infrared = displayCounts(4);
    // Day or night: the near-infrared channel is almost empty at night.
    const auto nir = percentiles(nirCounts, from, to, 0.5, 0.97);
    const bool day = present_[1] > 0 && nir.second > 160.0;
    QImage img(w, h, QImage::Format_RGB32);
    if (img.isNull()) return img;
    if (day) {
        const auto r = percentiles(nirCounts, from, to, 0.005, 0.995);
        const auto b = percentiles(visible, from, to, 0.005, 0.995);
        for (int y = 0; y < h; ++y) {
            QRgb* o = reinterpret_cast<QRgb*>(img.scanLine(y));
            const std::size_t row = std::size_t(first + y * step) * std::size_t(width_);
            for (int x = 0; x < w; ++x) {
                const std::size_t i = row + std::size_t(x * step);
                const int rr = std::clamp(int((nirCounts[i] - r.first) * 255.0 / (r.second - r.first)), 0, 255);
                const int bb = std::clamp(int((visible[i] - b.first) * 255.0 / (b.second - b.first)), 0, 255);
                o[x] = qRgb(rr, rr, bb);
            }
        }
        if (what) *what = QStringLiteral("221 false colour");
    } else {
        const auto t = percentiles(infrared, from, to, 0.005, 0.995);
        // AVHRR's infrared counts already rise as the scene gets colder; MSU-MR's fall.
        const bool irInvert = instrument_ != QLatin1String("AVHRR");
        for (int y = 0; y < h; ++y) {
            QRgb* o = reinterpret_cast<QRgb*>(img.scanLine(y));
            const std::size_t row = std::size_t(first + y * step) * std::size_t(width_);
            for (int x = 0; x < w; ++x) {
                const int c = std::clamp(int((infrared[row + std::size_t(x * step)] - t.first) * 255.0 / (t.second - t.first)), 0, 255);
                const int v = irInvert ? 255 - c : c;
                o[x] = qRgb(v, v, v);
            }
        }
        if (what) *what = QStringLiteral("10.8 µm infrared (cold bright)");
    }
    return img;
}

QImage Imager::channel16(int slot) const {
    const int h = int(times_.size());
    QImage img(width_, h, QImage::Format_Grayscale16);
    if (img.isNull()) return img;
    for (int y = 0; y < h; ++y) {
        auto* o = reinterpret_cast<quint16*>(img.scanLine(y));
        const std::uint16_t* s = data_[std::size_t(slot)].data() + std::size_t(y) * std::size_t(width_);
        for (int x = 0; x < width_; ++x) o[x] = quint16(std::min<int>(s[x], 1023) << 6);
    }
    return img;
}

QImage Imager::channel8(int slot, bool invert, bool clean) const {
    const int h = int(times_.size());
    QImage img(width_, h, QImage::Format_Grayscale8);
    if (img.isNull()) return img;
    const auto& d = clean ? displayCounts(slot) : data_[std::size_t(slot)];
    const auto p = percentiles(d, 0, d.size(), 0.005, 0.995);
    for (int y = 0; y < h; ++y) {
        uchar* o = img.scanLine(y);
        const std::uint16_t* s = d.data() + std::size_t(y) * std::size_t(width_);
        for (int x = 0; x < width_; ++x) {
            int v = std::clamp(int((s[x] - p.first) * 255.0 / (p.second - p.first) + 0.5), 0, 255);
            o[x] = uchar(invert ? 255 - v : v);
        }
    }
    return img;
}

QStringList Imager::save(const QString& dir, const QString& stem) const {
    std::lock_guard<std::mutex> lock(m_);
    QStringList written;
    if (times_.empty()) return written;
    QDir().mkpath(dir);

    if (!cadu_.empty()) {
        std::vector<std::uint8_t> outCadu = cadu_;
        bool isMeteorMsuMr = false;
        std::uint8_t passBestB12 = 0;
        double passDt = 0.15389;
        bool hasBismAnchor = false;
        std::size_t bismAnchorCadu = 0;
        std::uint32_t bismAnchorClock = 0;
        struct GapInsert {
            std::size_t prevRow = 0;
            std::size_t curRow = 0;
            std::size_t missing = 0;
            double tPrev = 0.0;
            double tCur = 0.0;
            std::array<std::uint16_t, 12> prevViews{};
            std::array<std::uint16_t, 12> curViews{};
        };
        std::vector<GapInsert> gapInserts;
        if (!lineCaduSpans_.empty() && cleaned_[0].size() == times_.size() * std::size_t(width_)) {
            isMeteorMsuMr = true;
            const std::size_t validRows = std::min(times_.size(), lineCaduSpans_.size());
            constexpr std::size_t kMeteorLineBits = 11850 * 8;
            auto expandRow = [&](std::size_t row, std::vector<std::size_t>& rowMap) {
                const auto& range = lineCaduSpans_[row];
                if (range.totalBits < kMeteorLineBits) return false;
                for (std::uint32_t i = 0; i < range.count; ++i) {
                    const auto& s = caduSpans_[range.offset + i];
                    for (std::uint32_t k = 0; k < s.length && std::size_t(s.lineBit) + k < kMeteorLineBits; ++k)
                        rowMap[std::size_t(s.lineBit) + k] = s.caduBit + k;
                }
                return true;
            };
            auto resolveBit = [&](std::size_t row, std::size_t lineBit, std::size_t& outBit) {
                const auto& range = lineCaduSpans_[row];
                for (std::uint32_t i = 0; i < range.count; ++i) {
                    const auto& s = caduSpans_[range.offset + i];
                    if (lineBit >= s.lineBit && lineBit < std::size_t(s.lineBit) + s.length) {
                        outBit = s.caduBit + (lineBit - s.lineBit);
                        return true;
                    }
                }
                return false;
            };

            // 1. Write despeckled 10-bit pixels for all 6 MSU-MR channels.
            std::vector<std::size_t> rowMap(kMeteorLineBits);
            for (std::size_t row = 0; row < validRows; ++row) {
                if (!expandRow(row, rowMap)) continue;
                for (int c = 0; c < 6; ++c) {
                    const auto& cleanCh = cleaned_[std::size_t(c)];
                    for (int x = 0; x < width_; ++x) {
                        const std::uint16_t val = std::min<std::uint16_t>(cleanCh[row * std::size_t(width_) + std::size_t(x)], 1023);
                        const std::size_t lineBitBase = std::size_t(50 + (x / 4) * 30 + c * 5) * 8 + std::size_t(x % 4) * 10;
                        for (int j = 0; j < 10; ++j) {
                            const std::size_t caduBit = rowMap[lineBitBase + std::size_t(j)];
                            const std::size_t byteIdx = caduBit / 8;
                            if (byteIdx >= outCadu.size()) continue;
                            const std::uint8_t mask = std::uint8_t(0x80u >> (caduBit % 8));
                            if ((val >> (9 - j)) & 1u) outCadu[byteIdx] |= mask;
                            else outCadu[byteIdx] &= ~mask;
                        }
                    }
                }
            }

            // 2. Soft-bit-guided header & calibration reconstruction (bytes 0..49).
            auto readBits = [&](std::size_t row, std::size_t startLineBit, int nBits) -> std::uint64_t {
                std::uint64_t val = 0;
                for (int j = 0; j < nBits; ++j) {
                    val <<= 1;
                    std::size_t caduBit = 0;
                    if (resolveBit(row, startLineBit + std::size_t(j), caduBit) &&
                        caduBit / 8 < outCadu.size()) {
                        val |= (outCadu[caduBit / 8] >> (7 - (caduBit % 8))) & 1u;
                    }
                }
                return val;
            };
            auto writeBits = [&](std::size_t row, std::size_t startLineBit, int nBits, std::uint64_t val) {
                for (int j = 0; j < nBits; ++j) {
                    std::size_t caduBit = 0;
                    if (!resolveBit(row, startLineBit + std::size_t(j), caduBit)) continue;
                    const std::size_t byteIdx = caduBit / 8;
                    if (byteIdx >= outCadu.size()) continue;
                    const std::uint8_t mask = std::uint8_t(0x80u >> (caduBit % 8));
                    if ((val >> (nBits - 1 - j)) & 1u) outCadu[byteIdx] |= mask;
                    else outCadu[byteIdx] &= ~mask;
                }
            };
            auto readByte = [&](std::size_t row, std::size_t byteIdx) -> std::uint8_t {
                return std::uint8_t(readBits(row, byteIdx * 8, 8));
            };
            auto writeByte = [&](std::size_t row, std::size_t byteIdx, std::uint8_t val) {
                writeBits(row, byteIdx * 8, 8, val);
            };
            auto isWeakRange = [&](std::size_t row, std::size_t startLineBit, int nBits) -> bool {
                if (row >= headerWeak_.size()) return false;
                for (int j = 0; j < nBits; ++j) {
                    const std::size_t bitPos = startLineBit + std::size_t(j);
                    const std::size_t byteIdx = bitPos / 8;
                    if (byteIdx >= 50) break;
                    if ((headerWeak_[row][byteIdx] >> (7 - (bitPos % 8))) & 1u) return true;
                }
                return false;
            };

            std::vector<std::uint8_t> validRow(validRows, 0);
            for (std::size_t row = 0; row < validRows; ++row)
                validRow[row] = lineCaduSpans_[row].totalBits >= kMeteorLineBits ? 1u : 0u;

            std::vector<std::pair<std::size_t, std::size_t>> segments;
            {
                std::size_t segStart = 0;
                for (std::size_t row = 1; row < validRows; ++row) {
                    if (row < quality_.size() && quality_[row].gap) {
                        segments.emplace_back(segStart, row);
                        segStart = row;
                    }
                }
                if (validRows > 0) segments.emplace_back(segStart, validRows);
            }

            // 2A. Sync marker (bytes 0..7): exact constant so SatDump's deframer never drops weak lines.
            constexpr std::uint64_t kMsuMrSync = 0x0218A7A392DD9ABFULL;
            for (std::size_t row = 0; row < validRows; ++row) {
                if (!validRow[row]) continue;
                writeBits(row, 0, 64, kMsuMrSync);
            }

            // 2B. Instrument ID & primary/backup set (byte 12): pass-wide majority vote.
            {
                std::array<std::size_t, 256> cleanVotes{};
                std::array<std::size_t, 256> allVotes{};
                std::size_t cleanTotal = 0;
                std::size_t allTotal = 0;
                for (std::size_t row = 0; row < validRows; ++row) {
                    if (!validRow[row]) continue;
                    const std::uint8_t b12 = readByte(row, 12);
                    ++allVotes[b12];
                    ++allTotal;
                    if (!isWeakRange(row, 12 * 8, 8)) {
                        ++cleanVotes[b12];
                        ++cleanTotal;
                    }
                }
                if (allTotal > 0) {
                    const auto& votes = cleanTotal > 0 ? cleanVotes : allVotes;
                    const std::uint8_t bestB12 = std::uint8_t(
                        std::distance(votes.begin(), std::max_element(votes.begin(), votes.end())));
                    passBestB12 = bestB12;
                    for (std::size_t row = 0; row < validRows; ++row) {
                        if (!validRow[row]) continue;
                        writeByte(row, 12, bestB12);
                    }
                }
            }

            // 2C. Line timestamps (bytes 8..11, Moscow HH:MM:SS + frac/255): per-segment monotonic clock fit.
            std::vector<double> rowOutTime(validRows, 0.0);
            std::vector<std::uint8_t> rowHasTime(validRows, 0);
            {
                std::vector<std::uint8_t> rawValid(validRows, 0);
                std::vector<std::uint8_t> tsWeak(validRows, 0);
                std::vector<double> rawSod(validRows, 0.0);
                for (std::size_t row = 0; row < validRows; ++row) {
                    if (!validRow[row]) continue;
                    const std::uint8_t b8 = readByte(row, 8);
                    const std::uint8_t b9 = readByte(row, 9);
                    const std::uint8_t b10 = readByte(row, 10);
                    const std::uint8_t b11 = readByte(row, 11);
                    rawValid[row] = (b8 < 24 && b9 < 60 && b10 < 60) ? 1u : 0u;
                    rawSod[row] = double(b8) * 3600.0 + double(b9) * 60.0 + double(b10) + double(b11) / 255.0;
                    tsWeak[row] = isWeakRange(row, 8 * 8, 32) ? 1u : 0u;
                }

                std::vector<double> deltas;
                for (const auto& [segStart, segEnd] : segments) {
                    for (std::size_t r = segStart + 1; r < segEnd; ++r) {
                        if (!rawValid[r] || !rawValid[r - 1] || tsWeak[r] || tsWeak[r - 1]) continue;
                        double d = rawSod[r] - rawSod[r - 1];
                        if (d < -43200.0) d += 86400.0;
                        if (d >= 0.12 && d <= 0.19) deltas.push_back(d);
                    }
                }
                double dt = 0.15389;
                if (deltas.size() >= 3) {
                    std::nth_element(deltas.begin(), deltas.begin() + long(deltas.size() / 2), deltas.end());
                    dt = deltas[deltas.size() / 2];
                }
                passDt = dt;

                constexpr long long kDayTicks = 86400LL * 255LL;
                auto writeTimestamp = [&](std::size_t r, double tOut, bool hasPrev, long long& prevTicks) -> double {
                    long long totalTicks = std::llround(tOut * 255.0);
                    if (hasPrev && totalTicks <= prevTicks)
                        totalTicks = prevTicks + 1;
                    const long long dayTicks = ((totalTicks % kDayTicks) + kDayTicks) % kDayTicks;
                    const long long sec = dayTicks / 255;
                    writeByte(r, 8, std::uint8_t(sec / 3600));
                    writeByte(r, 9, std::uint8_t((sec % 3600) / 60));
                    writeByte(r, 10, std::uint8_t(sec % 60));
                    writeByte(r, 11, std::uint8_t(dayTicks % 255));
                    prevTicks = totalTicks;
                    return double(totalTicks) / 255.0;
                };

                struct SegClock {
                    bool valid = false;
                    double tStart = 0.0;
                    double tEnd = 0.0;
                };
                std::vector<SegClock> segClock(segments.size());

                // Step 1: pass-wide unwrap reference modulo 86400 s.
                std::vector<std::size_t> refCands;
                for (std::size_t r = 0; r < validRows; ++r)
                    if (validRow[r] && rawValid[r] && !tsWeak[r]) refCands.push_back(r);
                if (refCands.size() < 10) {
                    refCands.clear();
                    for (std::size_t r = 0; r < validRows; ++r) {
                        const bool goodSync = r < quality_.size() && quality_[r].syncErrors <= 2;
                        if (validRow[r] && rawValid[r] && goodSync) refCands.push_back(r);
                    }
                }
                if (refCands.size() < 10) {
                    refCands.clear();
                    for (std::size_t r = 0; r < validRows; ++r)
                        if (validRow[r] && rawValid[r]) refCands.push_back(r);
                }
                if (!refCands.empty()) {
                    // Stride if huge so cluster scan stays O(1)-fast.
                    const std::size_t step = std::max<std::size_t>(1, refCands.size() / 400);
                    double passRef = rawSod[refCands[0]];
                    std::size_t bestCnt = 0;
                    for (std::size_t i = 0; i < refCands.size(); i += step) {
                        const double ti = rawSod[refCands[i]];
                        std::size_t cnt = 0;
                        for (std::size_t j = 0; j < refCands.size(); j += step) {
                            double diff = rawSod[refCands[j]] - ti;
                            while (diff > 43200.0) diff -= 86400.0;
                            while (diff < -43200.0) diff += 86400.0;
                            if (std::abs(diff) <= 1800.0) ++cnt;
                        }
                        if (cnt > bestCnt) {
                            bestCnt = cnt;
                            passRef = ti;
                        }
                    }

                    std::vector<double> uAll(validRows, 0.0);
                    for (std::size_t r = 0; r < validRows; ++r) {
                        if (!validRow[r] || !rawValid[r]) continue;
                        double v = rawSod[r];
                        while (v - passRef > 43200.0) v -= 86400.0;
                        while (v - passRef < -43200.0) v += 86400.0;
                        uAll[r] = v;
                    }

                    // Step 2: per-segment weighted MODE fit (resists asymmetric bit flips).
                    constexpr double kSecPerCadu = 8192.0 / 665400.0;
                    struct SegCand {
                        bool hasFit = false;
                        double t0 = 0.0;
                        double segDt = 0.15389;
                        double tStart = 0.0;
                        double tEnd = 0.0;
                        std::size_t startCadu = 0;
                        std::size_t endCadu = 0;
                        std::size_t modeCount = 0;
                        std::size_t modeCleanCount = 0;
                        int modeWeight = 0;
                    };
                    std::vector<SegCand> cand(segments.size());
                    struct Pt {
                        double intercept = 0.0;
                        int weight = 0;
                        bool clean = false;
                    };
                    std::vector<Pt> pts;

                    for (std::size_t si = 0; si < segments.size(); ++si) {
                        const auto [segStart, segEnd] = segments[si];
                        std::size_t firstRow = segEnd, lastRow = segEnd;
                        pts.clear();
                        for (std::size_t r = segStart; r < segEnd; ++r) {
                            if (!validRow[r] || lineCaduSpans_[r].count == 0) continue;
                            if (firstRow == segEnd) firstRow = r;
                            lastRow = r;
                            if (!rawValid[r]) continue;
                            const bool goodSync = r < quality_.size() && quality_[r].syncErrors <= 2;
                            const bool clean = (!tsWeak[r]) || goodSync;
                            const int weight = (!tsWeak[r] ? 4 : 1) + (goodSync ? 2 : 0);
                            pts.push_back({uAll[r] - double(r - segStart) * dt, weight, clean});
                        }
                        if (firstRow == segEnd) continue;

                        const auto& firstRange = lineCaduSpans_[firstRow];
                        const auto& lastRange = lineCaduSpans_[lastRow];
                        const auto& lastSpan = caduSpans_[lastRange.offset + lastRange.count - 1];
                        cand[si].startCadu = caduSpans_[firstRange.offset].caduBit / 8192;
                        cand[si].endCadu = (lastSpan.caduBit + lastSpan.length - 1) / 8192;
                        if (pts.empty()) continue;

                        std::sort(pts.begin(), pts.end(),
                                  [](const Pt& a, const Pt& b) { return a.intercept < b.intercept; });
                        std::size_t bestL = 0, bestR = 0;
                        int bestWeight = -1;
                        std::size_t bestCount = 0;
                        std::size_t left = 0;
                        int winWeight = 0;
                        for (std::size_t right = 0; right < pts.size(); ++right) {
                            winWeight += pts[right].weight;
                            while (pts[right].intercept - pts[left].intercept > 0.10) {
                                winWeight -= pts[left].weight;
                                ++left;
                            }
                            const std::size_t winCount = right - left + 1;
                            if (winWeight > bestWeight || (winWeight == bestWeight && winCount > bestCount)) {
                                bestWeight = winWeight;
                                bestCount = winCount;
                                bestL = left;
                                bestR = right;
                            }
                        }

                        double wSum = 0.0, wVal = 0.0;
                        std::size_t cleanCnt = 0;
                        for (std::size_t i = bestL; i <= bestR; ++i) {
                            wSum += double(pts[i].weight);
                            wVal += double(pts[i].weight) * pts[i].intercept;
                            if (pts[i].clean) ++cleanCnt;
                        }
                        double t0 = wVal / wSum;
                        double segDt = dt;

                        // Refine (t0, segDt) with OLS on inliers.
                        {
                            double sumX = 0.0, sumY = 0.0, sumXX = 0.0, sumXY = 0.0;
                            std::size_t nIn = 0;
                            std::size_t minR = segEnd, maxR = segStart;
                            for (std::size_t r = segStart; r < segEnd; ++r) {
                                if (!validRow[r] || !rawValid[r]) continue;
                                const double x = double(r - segStart);
                                const double y = uAll[r];
                                if (std::abs(y - (t0 + x * dt)) <= 0.05) {
                                    sumX += x;
                                    sumY += y;
                                    sumXX += x * x;
                                    sumXY += x * y;
                                    ++nIn;
                                    minR = std::min(minR, r);
                                    maxR = std::max(maxR, r);
                                }
                            }
                            if (nIn >= 10 && maxR >= minR && (maxR - minR) >= 20) {
                                const double dn = double(nIn);
                                const double denom = dn * sumXX - sumX * sumX;
                                if (std::abs(denom) > 1e-9) {
                                    const double slope = (dn * sumXY - sumX * sumY) / denom;
                                    if (slope >= 0.150 && slope <= 0.158) {
                                        segDt = slope;
                                        t0 = (sumY - segDt * sumX) / dn;
                                    }
                                }
                            }
                        }

                        cand[si].hasFit = true;
                        cand[si].t0 = t0;
                        cand[si].segDt = segDt;
                        cand[si].tStart = t0 + double(firstRow - segStart) * segDt;
                        cand[si].tEnd = t0 + double(lastRow - segStart) * segDt;
                        cand[si].modeCount = bestCount;
                        cand[si].modeCleanCount = cleanCnt;
                        cand[si].modeWeight = bestWeight;
                    }

                    // Step 3: cross-segment monotonic backbone (maximum-weight increasing chain DP).
                    std::size_t maxModeCount = 0;
                    for (const auto& c : cand)
                        if (c.hasFit) maxModeCount = std::max(maxModeCount, c.modeCount);
                    const std::size_t minAnchorCount = maxModeCount >= 2 ? 2 : 1;

                    const std::size_t numSegs = segments.size();
                    std::vector<int> dp(numSegs, -1);
                    std::vector<int> parent(numSegs, -1);
                    int bestDp = -1;
                    std::size_t bestEnd = 0;

                    for (std::size_t cur = 0; cur < numSegs; ++cur) {
                        if (!cand[cur].hasFit || cand[cur].modeCount < minAnchorCount) continue;
                        dp[cur] = cand[cur].modeWeight;
                        const bool curStrong = cand[cur].modeCount >= 5 && cand[cur].modeCleanCount >= 3;
                        for (std::size_t prev = 0; prev < cur; ++prev) {
                            if (dp[prev] < 0) continue;
                            const double minPhysDt =
                                double(std::int64_t(cand[cur].startCadu) - std::int64_t(cand[prev].endCadu)) * kSecPerCadu;
                            const double gap = cand[cur].tStart - cand[prev].tEnd;
                            if (gap < std::max(0.05, minPhysDt - 1.0)) continue;
                            const bool prevStrong = cand[prev].modeCount >= 5 && cand[prev].modeCleanCount >= 3;
                            if (gap > std::max(60.0, minPhysDt + 60.0) && !(prevStrong && curStrong)) continue;
                            if (dp[prev] + cand[cur].modeWeight > dp[cur]) {
                                dp[cur] = dp[prev] + cand[cur].modeWeight;
                                parent[cur] = int(prev);
                            }
                        }
                        if (dp[cur] > bestDp) {
                            bestDp = dp[cur];
                            bestEnd = cur;
                        }
                    }

                    std::vector<std::uint8_t> inBackbone(numSegs, 0);
                    if (bestDp >= 0) {
                        int idx = int(bestEnd);
                        while (idx >= 0) {
                            inBackbone[std::size_t(idx)] = 1u;
                            idx = parent[std::size_t(idx)];
                        }
                    }

                    for (std::size_t si = 0; si < numSegs; ++si) {
                        if (!inBackbone[si]) continue;
                        const auto [segStart, segEnd] = segments[si];
                        const double t0 = cand[si].t0;
                        const double segDt = cand[si].segDt;
                        bool hasPrevSegOut = false;
                        double firstSegOut = 0.0;
                        double prevSegOut = 0.0;
                        long long prevSegTicks = 0;
                        for (std::size_t r = segStart; r < segEnd; ++r) {
                            if (!validRow[r]) continue;
                            const double tFit = t0 + double(r - segStart) * segDt;
                            const double ur = uAll[r];
                            const bool keepRaw =
                                rawValid[r] &&
                                std::abs(ur - tFit) <= 0.05 &&
                                (!tsWeak[r] || std::abs(ur - tFit) <= 0.015) &&
                                (!hasPrevSegOut || ur > prevSegOut);
                            if (keepRaw) {
                                prevSegOut = ur;
                                prevSegTicks = std::llround(ur * 255.0);
                            } else {
                                const double tOut = (!hasPrevSegOut || tFit > prevSegOut) ? tFit : (prevSegOut + segDt);
                                prevSegOut = writeTimestamp(r, tOut, hasPrevSegOut, prevSegTicks);
                            }
                            rowOutTime[r] = prevSegOut;
                            rowHasTime[r] = 1u;
                            if (!hasPrevSegOut) {
                                firstSegOut = prevSegOut;
                                hasPrevSegOut = true;
                            }
                        }
                        if (hasPrevSegOut)
                            segClock[si] = {true, firstSegOut, prevSegOut};
                    }

                    // Step 4: fill unanchored segments using physical CADU positions.
                    std::size_t runStart = 0;
                    while (runStart < numSegs) {
                        if (segClock[runStart].valid) {
                            ++runStart;
                            continue;
                        }
                        std::size_t runEnd = runStart;
                        while (runEnd < numSegs && !segClock[runEnd].valid) ++runEnd;

                        bool hasPrevIdx = runStart > 0;
                        std::size_t prevIdx = hasPrevIdx ? (runStart - 1) : 0;
                        while (hasPrevIdx && !segClock[prevIdx].valid) {
                            if (prevIdx == 0) { hasPrevIdx = false; break; }
                            --prevIdx;
                        }
                        bool hasNextIdx = runEnd < numSegs;
                        std::size_t nextIdx = runEnd;
                        while (hasNextIdx && !segClock[nextIdx].valid) {
                            if (++nextIdx >= numSegs) { hasNextIdx = false; break; }
                        }

                        struct UnanchSeg {
                            std::size_t si = 0;
                            std::vector<std::size_t> rows;
                            std::size_t startCadu = 0;
                            std::size_t endCadu = 0;
                        };
                        std::vector<UnanchSeg> run;
                        std::size_t totalRunRows = 0;
                        for (std::size_t si = runStart; si < runEnd; ++si) {
                            const auto [segStart, segEnd] = segments[si];
                            UnanchSeg u;
                            u.si = si;
                            for (std::size_t r = segStart; r < segEnd; ++r)
                                if (validRow[r] && lineCaduSpans_[r].count > 0) u.rows.push_back(r);
                            if (u.rows.empty()) continue;
                            u.startCadu = cand[si].startCadu;
                            u.endCadu = cand[si].endCadu;
                            totalRunRows += u.rows.size();
                            run.push_back(std::move(u));
                        }

                        if (!run.empty()) {
                            if (hasPrevIdx && hasNextIdx && segClock[nextIdx].tStart > segClock[prevIdx].tEnd) {
                                const double avail = segClock[nextIdx].tStart - segClock[prevIdx].tEnd;
                                const double totalCaduSpan = std::max(
                                    1.0, double(std::int64_t(cand[nextIdx].startCadu) - std::int64_t(cand[prevIdx].endCadu)));
                                if (avail <= double(totalRunRows + 1) * dt) {
                                    const double stepDt = avail / double(totalRunRows + 1);
                                    double tCur = segClock[prevIdx].tEnd + stepDt;
                                    bool hasPrev = false;
                                    long long prevTicks = 0;
                                    for (const auto& u : run) {
                                        for (std::size_t r : u.rows) {
                                            const double tWritten = writeTimestamp(r, tCur, hasPrev, prevTicks);
                                            rowOutTime[r] = tWritten;
                                            rowHasTime[r] = 1u;
                                            hasPrev = true;
                                            tCur += stepDt;
                                        }
                                    }
                                } else {
                                    double floorTime = segClock[prevIdx].tEnd;
                                    std::size_t remRows = totalRunRows;
                                    for (const auto& u : run) {
                                        const double frac = std::clamp(
                                            double(std::int64_t(u.startCadu) - std::int64_t(cand[prevIdx].endCadu)) / totalCaduSpan,
                                            0.0, 1.0);
                                        const double idealStart = segClock[prevIdx].tEnd + frac * avail;
                                        const double maxStart = segClock[nextIdx].tStart - double(remRows) * dt;
                                        const double tBegin = std::clamp(idealStart, floorTime + dt, std::max(floorTime + dt, maxStart));
                                        bool hasPrev = false;
                                        long long prevTicks = 0;
                                        double lastWritten = floorTime;
                                        for (std::size_t k = 0; k < u.rows.size(); ++k) {
                                            lastWritten = writeTimestamp(u.rows[k], tBegin + double(k) * dt, hasPrev, prevTicks);
                                            rowOutTime[u.rows[k]] = lastWritten;
                                            rowHasTime[u.rows[k]] = 1u;
                                            hasPrev = true;
                                        }
                                        floorTime = lastWritten;
                                        remRows -= u.rows.size();
                                    }
                                }
                            } else if (hasPrevIdx) {
                                double floorTime = segClock[prevIdx].tEnd;
                                std::size_t floorCadu = cand[prevIdx].endCadu;
                                for (const auto& u : run) {
                                    const double caduDt =
                                        double(std::max<std::int64_t>(0, std::int64_t(u.startCadu) - std::int64_t(floorCadu))) * kSecPerCadu;
                                    const double tBegin = floorTime + std::max(dt, caduDt);
                                    bool hasPrev = false;
                                    long long prevTicks = 0;
                                    double lastWritten = floorTime;
                                    for (std::size_t k = 0; k < u.rows.size(); ++k) {
                                        lastWritten = writeTimestamp(u.rows[k], tBegin + double(k) * dt, hasPrev, prevTicks);
                                        rowOutTime[u.rows[k]] = lastWritten;
                                        rowHasTime[u.rows[k]] = 1u;
                                        hasPrev = true;
                                    }
                                    floorTime = lastWritten;
                                    floorCadu = u.endCadu;
                                }
                            } else if (hasNextIdx) {
                                double ceilTime = segClock[nextIdx].tStart;
                                std::size_t ceilCadu = cand[nextIdx].startCadu;
                                for (std::size_t ri = run.size(); ri > 0; --ri) {
                                    const auto& u = run[ri - 1];
                                    const double caduDt =
                                        double(std::max<std::int64_t>(0, std::int64_t(ceilCadu) - std::int64_t(u.endCadu))) * kSecPerCadu;
                                    const double segEndT = ceilTime - std::max(dt, caduDt);
                                    const double tBegin = segEndT - double(u.rows.size() - 1) * dt;
                                    bool hasPrev = false;
                                    long long prevTicks = 0;
                                    for (std::size_t k = 0; k < u.rows.size(); ++k) {
                                        const double tWritten = writeTimestamp(u.rows[k], tBegin + double(k) * dt, hasPrev, prevTicks);
                                        rowOutTime[u.rows[k]] = tWritten;
                                        rowHasTime[u.rows[k]] = 1u;
                                        hasPrev = true;
                                    }
                                    ceilTime = rowOutTime[u.rows[0]];
                                    ceilCadu = u.startCadu;
                                }
                            }
                        }

                        runStart = runEnd;
                    }
                }
            }

            // 2D. Analog TLM blackbody temperatures (bytes 22..27, signed int8_t).
            // Do NOT mutate byte 13: it is a cycling telemetry index (0x00..0x3C+) where
            // Hamming-1 neighbors such as 0x1F carry different telemetry banks.
            {
                std::vector<std::size_t> analogRows;
                for (std::size_t row = 0; row < validRows; ++row) {
                    if (!validRow[row]) continue;
                    if (readByte(row, 13) == 0x0F) analogRows.push_back(row);
                }

                if (analogRows.size() >= 3) {
                    const std::size_t nAnalog = analogRows.size();
                    constexpr std::size_t kTempRadius = 20;
                    std::vector<std::int8_t> vals(nAnalog, 0);
                    std::vector<std::uint8_t> clean(nAnalog, 0);
                    std::vector<std::uint8_t> goodSync(nAnalog, 0);
                    std::vector<double> smooth(nAnalog, 0.0);
                    std::vector<std::uint8_t> anchored(nAnalog, 0);
                    std::vector<int> buf;
                    buf.reserve(std::max(nAnalog, 2 * kTempRadius + 1));

                    for (std::size_t byteIdx = 22; byteIdx <= 27; ++byteIdx) {
                        for (std::size_t i = 0; i < nAnalog; ++i) {
                            const std::size_t r = analogRows[i];
                            vals[i] = static_cast<std::int8_t>(readByte(r, byteIdx));
                            clean[i] = (!isWeakRange(r, 13 * 8, 8) && !isWeakRange(r, byteIdx * 8, 8)) ? 1u : 0u;
                            goodSync[i] = (r < quality_.size() && quality_[r].syncErrors <= 2) ? 1u : 0u;
                        }

                        // Pass-wide robust anchor.
                        buf.clear();
                        for (std::size_t i = 0; i < nAnalog; ++i)
                            if (clean[i] && goodSync[i]) buf.push_back(int(vals[i]));
                        if (buf.size() < 5) {
                            buf.clear();
                            for (std::size_t i = 0; i < nAnalog; ++i)
                                if (clean[i]) buf.push_back(int(vals[i]));
                        }
                        if (buf.size() < 3) {
                            buf.clear();
                            for (std::size_t i = 0; i < nAnalog; ++i)
                                buf.push_back(int(vals[i]));
                        }
                        std::nth_element(buf.begin(), buf.begin() + long(buf.size() / 2), buf.end());
                        const int passMed = buf[buf.size() / 2];

                        // Local smooth anchors gated within +-5 K (+-10 LSB) of passMed.
                        for (std::size_t i = 0; i < nAnalog; ++i) {
                            const std::size_t lo = i > kTempRadius ? i - kTempRadius : 0;
                            const std::size_t hi = std::min(nAnalog, i + kTempRadius + 1);
                            buf.clear();
                            for (std::size_t j = lo; j < hi; ++j) {
                                const int v = int(vals[j]);
                                if (clean[j] && std::abs(v - passMed) <= 10) buf.push_back(v);
                            }
                            if (buf.size() < 3) {
                                buf.clear();
                                for (std::size_t j = lo; j < hi; ++j) {
                                    const int v = int(vals[j]);
                                    if (std::abs(v - passMed) <= 10) buf.push_back(v);
                                }
                            }
                            if (buf.size() >= 3) {
                                std::nth_element(buf.begin(), buf.begin() + long(buf.size() / 2), buf.end());
                                const int m = buf[buf.size() / 2];
                                double sum = 0.0;
                                std::size_t cnt = 0;
                                for (int v : buf) {
                                    if (std::abs(v - m) <= 2) {
                                        sum += double(v);
                                        ++cnt;
                                    }
                                }
                                smooth[i] = cnt > 0 ? (sum / double(cnt)) : double(m);
                                anchored[i] = 1u;
                            } else {
                                anchored[i] = 0u;
                            }
                        }

                        // Linear interpolation / nearest-anchor hold for unanchored rows.
                        for (std::size_t i = 0; i < nAnalog; ++i) {
                            if (anchored[i]) continue;
                            std::size_t left = i;
                            bool hasLeft = false;
                            while (left > 0) {
                                --left;
                                if (anchored[left]) {
                                    hasLeft = true;
                                    break;
                                }
                            }
                            std::size_t right = i + 1;
                            bool hasRight = false;
                            while (right < nAnalog) {
                                if (anchored[right]) {
                                    hasRight = true;
                                    break;
                                }
                                ++right;
                            }
                            if (hasLeft && hasRight) {
                                const double frac = double(i - left) / double(right - left);
                                smooth[i] = smooth[left] + frac * (smooth[right] - smooth[left]);
                            } else if (hasLeft) {
                                smooth[i] = smooth[left];
                            } else if (hasRight) {
                                smooth[i] = smooth[right];
                            } else {
                                smooth[i] = double(passMed);
                            }
                        }

                        for (std::size_t i = 0; i < nAnalog; ++i) {
                            const int outVal = std::clamp(int(std::lround(smooth[i])), -128, 127);
                            writeByte(analogRows[i], byteIdx, static_cast<std::uint8_t>(static_cast<std::int8_t>(outVal)));
                        }
                    }
                }
            }

            // 2E. Cold & hot calibration views (bytes 35..49, 12 x 10-bit words):
            // pass-wide clean anchor + gated wide clean local mean + interpolation + box smooth.
            {
                constexpr int kCalWords = 12;
                constexpr std::size_t kCalStartBit = 35 * 8;
                constexpr std::size_t kCalRadius = 150;
                constexpr std::size_t kSmoothRadius = 15;
                std::vector<std::size_t> validList;
                validList.reserve(validRows);
                std::vector<std::array<std::uint16_t, kCalWords>> calWords(validRows);
                std::vector<std::array<std::uint8_t, kCalWords>> calWeak(validRows);
                for (std::size_t row = 0; row < validRows; ++row) {
                    if (!validRow[row]) continue;
                    validList.push_back(row);
                    for (int w = 0; w < kCalWords; ++w) {
                        const std::size_t bitPos = kCalStartBit + std::size_t(w * 10);
                        calWords[row][std::size_t(w)] = std::uint16_t(readBits(row, bitPos, 10));
                        calWeak[row][std::size_t(w)] = isWeakRange(row, bitPos, 10) ? 1u : 0u;
                    }
                }

                if (!validList.empty()) {
                    const std::size_t m = validList.size();
                    std::vector<double> smooth(m, 0.0);
                    std::vector<double> finalVal(m, 0.0);
                    std::vector<std::uint8_t> anchored(m, 0);
                    std::vector<int> buf;
                    buf.reserve(std::max(m, 2 * kCalRadius + 1));

                    for (int w = 0; w < kCalWords; ++w) {
                        const std::size_t ws = std::size_t(w);
                        bool hasNonEdge = false;
                        for (std::size_t r : validList) {
                            const int v = int(calWords[r][ws]);
                            if (v > 0 && v < 1023) {
                                hasNonEdge = true;
                                break;
                            }
                        }

                        // Step A: pass-wide clean reference.
                        buf.clear();
                        for (std::size_t r : validList) {
                            const int v = int(calWords[r][ws]);
                            const bool goodSync = r < quality_.size() && quality_[r].syncErrors <= 2;
                            if (!calWeak[r][ws] && goodSync && (!hasNonEdge || (v > 0 && v < 1023)))
                                buf.push_back(v);
                        }
                        if (buf.size() < 20) {
                            buf.clear();
                            for (std::size_t r : validList) {
                                const int v = int(calWords[r][ws]);
                                if (!calWeak[r][ws] && (!hasNonEdge || (v > 0 && v < 1023)))
                                    buf.push_back(v);
                            }
                        }
                        if (buf.size() < 5) {
                            buf.clear();
                            for (std::size_t r : validList) {
                                const int v = int(calWords[r][ws]);
                                if (!hasNonEdge || (v > 0 && v < 1023))
                                    buf.push_back(v);
                            }
                        }
                        if (buf.empty()) {
                            for (std::size_t r : validList)
                                buf.push_back(int(calWords[r][ws]));
                        }
                        std::nth_element(buf.begin(), buf.begin() + long(buf.size() / 2), buf.end());
                        const int passMed = buf[buf.size() / 2];

                        // Step B: wide gated clean local mean (radius 150 -> ~46 s window).
                        for (std::size_t i = 0; i < m; ++i) {
                            const std::size_t lo = i > kCalRadius ? i - kCalRadius : 0;
                            const std::size_t hi = std::min(m, i + kCalRadius + 1);
                            buf.clear();
                            for (std::size_t j = lo; j < hi; ++j) {
                                const std::size_t r = validList[j];
                                const int v = int(calWords[r][ws]);
                                if (!calWeak[r][ws] && (!hasNonEdge || (v > 0 && v < 1023)) &&
                                    std::abs(v - passMed) <= 40) {
                                    buf.push_back(v);
                                }
                            }
                            if (buf.size() >= 15) {
                                std::nth_element(buf.begin(), buf.begin() + long(buf.size() / 2), buf.end());
                                const int mi = buf[buf.size() / 2];
                                double sum = 0.0;
                                std::size_t cnt = 0;
                                for (int v : buf) {
                                    if (std::abs(v - mi) <= 4) {
                                        sum += double(v);
                                        ++cnt;
                                    }
                                }
                                smooth[i] = cnt > 0 ? (sum / double(cnt)) : double(mi);
                                anchored[i] = 1u;
                            } else {
                                anchored[i] = 0u;
                            }
                        }

                        // Step C: linear interpolation and nearest-anchor hold for unanchored rows.
                        for (std::size_t i = 0; i < m; ++i) {
                            if (anchored[i]) continue;
                            std::size_t left = i;
                            bool hasLeft = false;
                            while (left > 0) {
                                --left;
                                if (anchored[left]) {
                                    hasLeft = true;
                                    break;
                                }
                            }
                            std::size_t right = i + 1;
                            bool hasRight = false;
                            while (right < m) {
                                if (anchored[right]) {
                                    hasRight = true;
                                    break;
                                }
                                ++right;
                            }
                            if (hasLeft && hasRight) {
                                const double frac = double(i - left) / double(right - left);
                                smooth[i] = smooth[left] + frac * (smooth[right] - smooth[left]);
                            } else if (hasLeft) {
                                smooth[i] = smooth[left];
                            } else if (hasRight) {
                                smooth[i] = smooth[right];
                            } else {
                                smooth[i] = double(passMed);
                            }
                        }

                        // Step D: gentle final box smooth (radius 15).
                        for (std::size_t i = 0; i < m; ++i) {
                            const std::size_t lo = i > kSmoothRadius ? i - kSmoothRadius : 0;
                            const std::size_t hi = std::min(m, i + kSmoothRadius + 1);
                            double sum = 0.0;
                            for (std::size_t j = lo; j < hi; ++j) sum += smooth[j];
                            finalVal[i] = sum / double(hi - lo);
                        }

                        const int minVal = (w >= 6 || hasNonEdge) ? 1 : 0;
                        const std::size_t bitPos = kCalStartBit + std::size_t(w * 10);
                        for (std::size_t i = 0; i < m; ++i) {
                            const int outVal = std::clamp(int(std::lround(finalVal[i])), minVal, 1023);
                            writeBits(validList[i], bitPos, 10, std::uint64_t(outVal));
                        }
                    }
                }
            }

            // 2F. BIS-M clock reconstruction (16 bytes/CADU at offsets 6, 262, 518, 774).
            // SatDump combines BIS-M's calendar date (frame[6..9], LE32 Moscow seconds) with
            // MSU-MR's time-of-day (bytes 8..11); bit flips in frame[6..9] jump bism_day and
            // trip SatDump's timestamp filter into black horizontal lines on Sun Angle.
            {
                const std::size_t numCadus = outCadu.size() / 1024;
                const std::size_t totalBismBits = numCadus * 128;
                auto bismLoc = [](std::size_t p, std::size_t& byteIdx, std::uint8_t& mask) {
                    const std::size_t caduIdx = p >> 7;
                    const std::size_t bitInCadu = p & 127;
                    const std::size_t byteInCadu = bitInCadu >> 3;
                    const std::size_t chunk = byteInCadu >> 2;
                    const std::size_t offInChunk = byteInCadu & 3;
                    byteIdx = caduIdx * 1024 + (6 + chunk * 256) + offInChunk;
                    mask = std::uint8_t(0x80u >> (bitInCadu & 7));
                };
                auto readBismBit = [&](std::size_t p) -> std::uint32_t {
                    std::size_t byteIdx = 0;
                    std::uint8_t mask = 0;
                    bismLoc(p, byteIdx, mask);
                    return (outCadu[byteIdx] & mask) ? 1u : 0u;
                };
                auto writeBismBit = [&](std::size_t p, std::uint32_t bit) {
                    std::size_t byteIdx = 0;
                    std::uint8_t mask = 0;
                    bismLoc(p, byteIdx, mask);
                    if (bit) outCadu[byteIdx] |= mask;
                    else outCadu[byteIdx] &= ~mask;
                };
                auto readBismByte = [&](std::size_t startBit) -> std::uint8_t {
                    std::uint8_t v = 0;
                    for (int b = 0; b < 8; ++b)
                        v = std::uint8_t((v << 1) | readBismBit(startBit + std::size_t(b)));
                    return v;
                };
                auto writeBismByte = [&](std::size_t startBit, std::uint8_t val) {
                    for (int b = 0; b < 8; ++b)
                        writeBismBit(startBit + std::size_t(b), (val >> (7 - b)) & 1u);
                };
                auto readBismU32Be = [&](std::size_t startBit) -> std::uint32_t {
                    std::uint32_t v = 0;
                    for (int b = 0; b < 32; ++b)
                        v = (v << 1) | readBismBit(startBit + std::size_t(b));
                    return v;
                };
                auto writeBismU32Be = [&](std::size_t startBit, std::uint32_t val) {
                    for (int b = 0; b < 32; ++b)
                        writeBismBit(startBit + std::size_t(b), (val >> (31 - b)) & 1u);
                };

                struct BismClockFrame {
                    std::size_t startBit = 0;
                    std::size_t caduIdx = 0;
                    std::uint32_t rawClock = 0;
                };
                constexpr std::uint32_t kBismSync = 0x71DE2CD8u;
                std::vector<BismClockFrame> bframes;
                auto handleBismFrame = [&](std::size_t frameStart, std::size_t nonOverlapBits) {
                    if (nonOverlapBits < 80) {
                        if (nonOverlapBits >= 40) {
                            const std::uint8_t t = readBismByte(frameStart + 32);
                            if (t == 0 || t == 255) writeBismByte(frameStart + 32, 0x01);
                        }
                        return;
                    }
                    const std::uint8_t t = readBismByte(frameStart + 32);
                    if (t != 0 && t != 255) return;
                    const std::uint32_t rawClock =
                        std::uint32_t(readBismByte(frameStart + 48)) |
                        (std::uint32_t(readBismByte(frameStart + 56)) << 8) |
                        (std::uint32_t(readBismByte(frameStart + 64)) << 16) |
                        (std::uint32_t(readBismByte(frameStart + 72)) << 24);
                    bframes.push_back({frameStart, frameStart >> 7, rawClock});
                };

                // Mirror SatDump's SimpleDeframer(0x71DE2CD8, 32, 88 * 8, 0, false).
                std::uint32_t shifter = 0;
                bool inFrame = false;
                std::size_t frameStart = 0;
                std::size_t bitsInFrame = 0;
                for (std::size_t p = 0; p < totalBismBits; ++p) {
                    shifter = (shifter << 1) | readBismBit(p);
                    if (inFrame) {
                        ++bitsInFrame;
                        if (bitsInFrame == 704) {
                            handleBismFrame(frameStart, 704);
                            inFrame = false;
                        }
                    }
                    if (shifter == kBismSync && p >= 31) {
                        const std::size_t newStart = p - 31;
                        if (inFrame) {
                            const std::size_t nonOverlap = newStart >= frameStart ? (newStart - frameStart) : 0;
                            handleBismFrame(frameStart, nonOverlap);
                        }
                        inFrame = true;
                        frameStart = newStart;
                        bitsInFrame = 32;
                    }
                }

                if (bframes.size() >= 3) {
                    const std::size_t n = bframes.size();
                    constexpr double kSecPerCadu = 8192.0 / 665400.0;

                    // Step A: largest +-3600 s cluster rejects corrupted upper clock bits.
                    std::uint32_t clusterRef = bframes[0].rawClock;
                    std::size_t bestCount = 0;
                    for (std::size_t i = 0; i < n; ++i) {
                        const std::int64_t ti = std::int64_t(bframes[i].rawClock);
                        std::size_t cnt = 0;
                        for (std::size_t j = 0; j < n; ++j) {
                            if (std::abs(std::int64_t(bframes[j].rawClock) - ti) <= 3600)
                                ++cnt;
                        }
                        if (cnt > bestCount) {
                            bestCount = cnt;
                            clusterRef = bframes[i].rawClock;
                        }
                    }

                    std::vector<std::size_t> clusterIdx;
                    clusterIdx.reserve(n);
                    for (std::size_t i = 0; i < n; ++i) {
                        if (std::abs(std::int64_t(bframes[i].rawClock) - std::int64_t(clusterRef)) <= 3600)
                            clusterIdx.push_back(i);
                    }

                    // Step B: strict local inliers (+-10 s vs rolling CADU-adjusted median).
                    std::vector<std::uint8_t> strictInlier(n, 0);
                    std::vector<std::size_t> strictIdx;
                    strictIdx.reserve(clusterIdx.size());
                    std::vector<double> preds;
                    preds.reserve(32);
                    for (std::size_t ci = 0; ci < clusterIdx.size(); ++ci) {
                        const std::size_t fi = clusterIdx[ci];
                        const std::size_t lo = ci > 15 ? ci - 15 : 0;
                        const std::size_t hi = std::min(clusterIdx.size(), ci + 16);
                        preds.clear();
                        for (std::size_t cj = lo; cj < hi; ++cj) {
                            const std::size_t fj = clusterIdx[cj];
                            const double dc = double(std::int64_t(bframes[fi].caduIdx) - std::int64_t(bframes[fj].caduIdx));
                            preds.push_back(double(bframes[fj].rawClock) + dc * kSecPerCadu);
                        }
                        std::nth_element(preds.begin(), preds.begin() + long(preds.size() / 2), preds.end());
                        const double localMed = preds[preds.size() / 2];
                        if (std::abs(double(bframes[fi].rawClock) - localMed) <= 10.0) {
                            strictInlier[fi] = 1u;
                            strictIdx.push_back(fi);
                        }
                    }
                    const auto& anchors = strictIdx.size() >= 3 ? strictIdx : clusterIdx;

                    // Step C: rewrite corrupted clocks from up to 11 nearest strict anchors.
                    if (!anchors.empty()) {
                        hasBismAnchor = true;
                        bismAnchorCadu = bframes[anchors[0]].caduIdx;
                        bismAnchorClock = bframes[anchors[0]].rawClock;
                        std::vector<std::pair<std::int64_t, std::size_t>> dists;
                        dists.reserve(anchors.size());
                        for (std::size_t fi = 0; fi < n; ++fi) {
                            dists.clear();
                            for (std::size_t sj : anchors) {
                                const std::int64_t d = std::abs(
                                    std::int64_t(bframes[fi].caduIdx) - std::int64_t(bframes[sj].caduIdx));
                                dists.emplace_back(d, sj);
                            }
                            const std::size_t k = std::min<std::size_t>(11, dists.size());
                            if (k < dists.size())
                                std::nth_element(dists.begin(), dists.begin() + long(k), dists.end());
                            preds.clear();
                            for (std::size_t idx = 0; idx < k; ++idx) {
                                const std::size_t sj = dists[idx].second;
                                const double dc = double(std::int64_t(bframes[fi].caduIdx) - std::int64_t(bframes[sj].caduIdx));
                                preds.push_back(double(bframes[sj].rawClock) + dc * kSecPerCadu);
                            }
                            std::nth_element(preds.begin(), preds.begin() + long(preds.size() / 2), preds.end());
                            const double expected = preds[preds.size() / 2];
                            if (!strictInlier[fi] || std::abs(double(bframes[fi].rawClock) - expected) > 5.0) {
                                const std::uint32_t cleanClock = std::uint32_t(
                                    std::clamp<long long>(std::llround(expected), 0LL, 0xFFFFFFFFLL));
                                const std::size_t sb = bframes[fi].startBit;
                                writeBismByte(sb + 48, std::uint8_t(cleanClock & 0xFFu));
                                writeBismByte(sb + 56, std::uint8_t((cleanClock >> 8) & 0xFFu));
                                writeBismByte(sb + 64, std::uint8_t((cleanClock >> 16) & 0xFFu));
                                writeBismByte(sb + 72, std::uint8_t((cleanClock >> 24) & 0xFFu));
                            }
                        }

                        // Step D: ensure valid bism_day before the first MSU-MR line.
                        std::size_t firstMsuCadu = numCadus;
                        for (std::size_t r = 0; r < validRows; ++r) {
                            if (!validRow[r]) continue;
                            if (lineCaduSpans_[r].count > 0) {
                                firstMsuCadu = caduSpans_[lineCaduSpans_[r].offset].caduBit / (1024 * 8);
                                break;
                            }
                        }
                        if (bframes[0].caduIdx > firstMsuCadu) {
                            const std::size_t refIdx = anchors[0];
                            const std::size_t refCadu = bframes[refIdx].caduIdx;
                            const std::uint32_t refClock = bframes[refIdx].rawClock;
                            std::size_t pos = bframes[0].startBit;
                            while (pos >= 704) {
                                pos -= 704;
                                if ((pos >> 7) <= firstMsuCadu &&
                                    std::popcount(readBismU32Be(pos) ^ kBismSync) <= 6) {
                                    const double dc = double(std::int64_t(pos >> 7) - std::int64_t(refCadu));
                                    const double earlyClock = double(refClock) + dc * kSecPerCadu;
                                    const std::uint32_t cleanClock = std::uint32_t(
                                        std::clamp<long long>(std::llround(earlyClock), 0LL, 0xFFFFFFFFLL));
                                    writeBismU32Be(pos, kBismSync);
                                    writeBismByte(pos + 32, 0x00);
                                    writeBismByte(pos + 48, std::uint8_t(cleanClock & 0xFFu));
                                    writeBismByte(pos + 56, std::uint8_t((cleanClock >> 8) & 0xFFu));
                                    writeBismByte(pos + 64, std::uint8_t((cleanClock >> 16) & 0xFFu));
                                    writeBismByte(pos + 72, std::uint8_t((cleanClock >> 24) & 0xFFu));
                                    break;
                                }
                            }
                        }
                    }
                }
            }

            // Detect segment-boundary gaps for the second gap-filled CADU export (no line-count cap).
            if (segments.size() >= 2 && passDt > 0.0) {
                auto readViews = [&](std::size_t row) -> std::array<std::uint16_t, 12> {
                    std::array<std::uint16_t, 12> views{};
                    constexpr std::size_t kCalStartBit = 35 * 8;
                    for (int w = 0; w < 12; ++w)
                        views[std::size_t(w)] = std::uint16_t(readBits(row, kCalStartBit + std::size_t(w * 10), 10));
                    return views;
                };
                bool havePrevSegRow = false;
                std::size_t prevSegLastRow = 0;
                for (std::size_t si = 0; si < segments.size(); ++si) {
                    const auto [segStart, segEnd] = segments[si];
                    std::size_t firstValid = segEnd;
                    std::size_t lastValid = segEnd;
                    for (std::size_t r = segStart; r < segEnd; ++r) {
                        if (!validRow[r] || lineCaduSpans_[r].count == 0) continue;
                        if (firstValid == segEnd) firstValid = r;
                        lastValid = r;
                    }
                    if (firstValid == segEnd) continue;
                    if (havePrevSegRow && rowHasTime[prevSegLastRow] && rowHasTime[firstValid]) {
                        const double gapSec = rowOutTime[firstValid] - rowOutTime[prevSegLastRow];
                        if (gapSec > 0.0) {
                            const long long missingLL = std::llround(gapSec / passDt) - 1;
                            if (missingLL >= 1) {
                                gapInserts.push_back({
                                    prevSegLastRow,
                                    firstValid,
                                    static_cast<std::size_t>(missingLL),
                                    rowOutTime[prevSegLastRow],
                                    rowOutTime[firstValid],
                                    readViews(prevSegLastRow),
                                    readViews(firstValid),
                                });
                            }
                        }
                    }
                    prevSegLastRow = lastValid;
                    havePrevSegRow = true;
                }
            }
        }
        QSaveFile caduFile(QDir(dir).filePath(stem + QStringLiteral(".cadu")));
        if (caduFile.open(QIODevice::WriteOnly)) {
            caduFile.write(reinterpret_cast<const char*>(outCadu.data()), qint64(outCadu.size()));
            caduFile.commit();
        }

        // Second export: <stem>_GapFilled.cadu with synthetic black MSU-MR lines inserted at gaps.
        if (isMeteorMsuMr) {
            const std::uint8_t* gapData = outCadu.data();
            std::size_t gapSize = outCadu.size();
            std::vector<std::uint8_t> gapCadu;
            if (!gapInserts.empty()) {
                constexpr int kMsuStarts[4] = {22, 278, 534, 790};
                constexpr int kMsuLens[4] = {238, 238, 238, 234};
                constexpr int kBismOffsets[4] = {6, 262, 518, 774};
                constexpr int kMtvzaOffsets[4] = {14, 270, 526, 782};
                constexpr double kSecPerCadu = 8192.0 / 665400.0;
                constexpr long long kDayTicks = 86400LL * 255LL;
                constexpr std::uint8_t kMsuSyncBytes[8] = {0x02, 0x18, 0xA7, 0xA3, 0x92, 0xDD, 0x9A, 0xBF};

                auto zeroMsuBitsInCadu = [&](std::uint8_t* cadu, std::size_t fromBit, std::size_t toBit) {
                    if (fromBit >= toBit) return;
                    for (int p = 0; p < 4; ++p) {
                        const std::size_t rLo = std::size_t(kMsuStarts[p]) * 8;
                        const std::size_t rHi = std::size_t(kMsuStarts[p] + kMsuLens[p]) * 8;
                        const std::size_t lo = std::max(fromBit, rLo);
                        const std::size_t hi = std::min(toBit, rHi);
                        for (std::size_t b = lo; b < hi; ++b)
                            cadu[b >> 3] &= std::uint8_t(~(0x80u >> (b & 7)));
                    }
                };
                auto rowFirstBit = [&](std::size_t row) -> std::size_t {
                    return caduSpans_[lineCaduSpans_[row].offset].caduBit;
                };
                auto rowEndBit = [&](std::size_t row) -> std::size_t {
                    const auto& range = lineCaduSpans_[row];
                    const auto& last = caduSpans_[range.offset + range.count - 1];
                    return last.caduBit + last.length;
                };

                const std::size_t numCadus = outCadu.size() / 1024;
                std::size_t extraBytes = 0;
                for (const auto& g : gapInserts)
                    extraBytes += ((g.missing * 11850 + 947) / 948) * 1024;
                gapCadu.reserve(outCadu.size() + extraBytes);

                std::size_t copiedCadu = 0;
                std::size_t pendingZeroBeforeBit = 0;
                auto appendRealCadu = [&](std::size_t cIdx) {
                    const std::size_t off = gapCadu.size();
                    gapCadu.insert(gapCadu.end(), outCadu.data() + cIdx * 1024, outCadu.data() + (cIdx + 1) * 1024);
                    if (pendingZeroBeforeBit > 0) {
                        zeroMsuBitsInCadu(gapCadu.data() + off, 0, pendingZeroBeforeBit);
                        pendingZeroBeforeBit = 0;
                    }
                };

                std::vector<std::uint8_t> synthLine(11850, 0);
                std::memcpy(synthLine.data(), kMsuSyncBytes, 8);
                synthLine[12] = passBestB12;
                synthLine[13] = 0x01;  // Neither Analog (0x0F) nor Digital (0x00) TLM.

                for (const auto& g : gapInserts) {
                    const std::size_t endBitA = rowEndBit(g.prevRow);
                    const std::size_t startBitB = rowFirstBit(g.curRow);
                    if (endBitA == 0 || startBitB < endBitA) continue;
                    const std::size_t cA = (endBitA - 1) / 8192;
                    const std::size_t cB = startBitB / 8192;
                    if (cA >= numCadus || cB >= numCadus) continue;

                    while (copiedCadu <= cA && copiedCadu < numCadus)
                        appendRealCadu(copiedCadu++);

                    // Zero trailing MSU-MR bits in cA after prevRow finishes.
                    const std::size_t tailFrom = endBitA - cA * 8192;
                    if (tailFrom < 8192)
                        zeroMsuBitsInCadu(gapCadu.data() + gapCadu.size() - 1024, tailFrom, 8192);

                    // Allocate K synthetic CADUs carrying the g.missing black MSU-MR lines.
                    const std::size_t kSynthCadus = (g.missing * 11850 + 947) / 948;
                    const std::size_t synthBaseOffset = gapCadu.size();
                    gapCadu.resize(synthBaseOffset + kSynthCadus * 1024, 0);
                    for (std::size_t sc = 0; sc < kSynthCadus; ++sc) {
                        std::uint8_t* dst = gapCadu.data() + synthBaseOffset + sc * 1024;
                        dst[0] = 0x1A;
                        dst[1] = 0xCF;
                        dst[2] = 0xFC;
                        dst[3] = 0x1D;
                    }

                    std::size_t synthCaduIdx = 0;
                    int partIdx = 0;
                    int partOff = 0;
                    const double step = (g.tCur - g.tPrev) / double(g.missing + 1);
                    long long prevTicks = std::llround(g.tPrev * 255.0);
                    long long prevDay = static_cast<long long>(std::floor(g.tPrev / 86400.0));

                    for (std::size_t k = 0; k < g.missing; ++k) {
                        const double tk = g.tPrev + double(k + 1) * step;
                        long long ticks = std::llround(tk * 255.0);
                        if (ticks <= prevTicks) ticks = prevTicks + 1;
                        prevTicks = ticks;
                        const long long dayTicks = ((ticks % kDayTicks) + kDayTicks) % kDayTicks;
                        const long long sec = dayTicks / 255;
                        synthLine[8] = std::uint8_t(sec / 3600);
                        synthLine[9] = std::uint8_t((sec % 3600) / 60);
                        synthLine[10] = std::uint8_t(sec % 60);
                        synthLine[11] = std::uint8_t(dayTicks % 255);

                        // Linearly interpolate 12 x 10-bit calibration views into bytes 35..49.
                        std::memset(synthLine.data() + 35, 0, 15);
                        const double frac = double(k + 1) / double(g.missing + 1);
                        for (int w = 0; w < 12; ++w) {
                            const double interp = double(g.prevViews[std::size_t(w)]) +
                                                  frac * (double(g.curViews[std::size_t(w)]) - double(g.prevViews[std::size_t(w)]));
                            const int val = std::clamp(int(std::lround(interp)), 0, 1023);
                            const std::size_t bitBase = 35 * 8 + std::size_t(w * 10);
                            for (int j = 0; j < 10; ++j) {
                                if ((val >> (9 - j)) & 1) {
                                    const std::size_t bp = bitBase + std::size_t(j);
                                    synthLine[bp >> 3] |= std::uint8_t(0x80u >> (bp & 7));
                                }
                            }
                        }

                        // Emit a synthetic BIS-M Type 0 frame if this gap crosses Moscow midnight.
                        const long long curDay = static_cast<long long>(std::floor(double(ticks) / (255.0 * 86400.0)));
                        if (hasBismAnchor && curDay > prevDay && synthCaduIdx + 6 <= kSynthCadus) {
                            prevDay = curDay;
                            std::array<std::uint8_t, 88> bismFrame{};
                            bismFrame[0] = 0x71;
                            bismFrame[1] = 0xDE;
                            bismFrame[2] = 0x2C;
                            bismFrame[3] = 0xD8;
                            bismFrame[4] = 0x00;
                            const double elapsed = (double(ticks) / 255.0 - g.tPrev) +
                                                   double(std::int64_t(cA) - std::int64_t(bismAnchorCadu)) * kSecPerCadu;
                            const std::uint32_t newClock = std::uint32_t(
                                std::clamp<long long>(std::int64_t(bismAnchorClock) + std::llround(elapsed),
                                                      0LL, 0xFFFFFFFFLL));
                            bismFrame[6] = std::uint8_t(newClock & 0xFFu);
                            bismFrame[7] = std::uint8_t((newClock >> 8) & 0xFFu);
                            bismFrame[8] = std::uint8_t((newClock >> 16) & 0xFFu);
                            bismFrame[9] = std::uint8_t((newClock >> 24) & 0xFFu);
                            std::size_t bi = 0;
                            for (std::size_t sc = 0; sc < 6 && bi < bismFrame.size(); ++sc) {
                                std::uint8_t* dst = gapCadu.data() + synthBaseOffset + (synthCaduIdx + sc) * 1024;
                                for (int chunk = 0; chunk < 4 && bi < bismFrame.size(); ++chunk) {
                                    for (int j = 0; j < 4 && bi < bismFrame.size(); ++j)
                                        dst[kBismOffsets[chunk] + j] = bismFrame[bi++];
                                }
                            }
                        }

                        // Copy 11,850 bytes of synthLine into synthetic CADU MSU-MR slots.
                        std::size_t srcOff = 0;
                        while (srcOff < synthLine.size()) {
                            const int avail = kMsuLens[partIdx] - partOff;
                            const std::size_t take = std::min<std::size_t>(std::size_t(avail), synthLine.size() - srcOff);
                            std::uint8_t* dst = gapCadu.data() + synthBaseOffset + synthCaduIdx * 1024 +
                                                std::size_t(kMsuStarts[partIdx] + partOff);
                            std::memcpy(dst, synthLine.data() + srcOff, take);
                            srcOff += take;
                            partOff += int(take);
                            if (partOff == kMsuLens[partIdx]) {
                                partOff = 0;
                                if (++partIdx == 4) {
                                    partIdx = 0;
                                    ++synthCaduIdx;
                                }
                            }
                        }
                    }

                    // Preserve real BIS-M & MTVZA inside intermediate/shared boundary CADUs without stray MSU-MR bits.
                    if (cA < cB) {
                        while (copiedCadu < cB && copiedCadu < numCadus) {
                            appendRealCadu(copiedCadu++);
                            zeroMsuBitsInCadu(gapCadu.data() + gapCadu.size() - 1024, 0, 8192);
                        }
                        pendingZeroBeforeBit = startBitB - cB * 8192;
                    } else {
                        const std::size_t off = gapCadu.size();
                        gapCadu.insert(gapCadu.end(), outCadu.data() + cA * 1024, outCadu.data() + (cA + 1) * 1024);
                        std::uint8_t* dup = gapCadu.data() + off;
                        for (int chunk = 0; chunk < 4; ++chunk) {
                            std::memset(dup + kBismOffsets[chunk], 0, 4);
                            std::memset(dup + kMtvzaOffsets[chunk], 0, 8);
                        }
                        zeroMsuBitsInCadu(dup, 0, startBitB - cB * 8192);
                    }
                }

                while (copiedCadu < numCadus)
                    appendRealCadu(copiedCadu++);
                if (outCadu.size() > numCadus * 1024)
                    gapCadu.insert(gapCadu.end(), outCadu.data() + numCadus * 1024, outCadu.data() + outCadu.size());

                gapData = gapCadu.data();
                gapSize = gapCadu.size();
            }

            QSaveFile gapFile(QDir(dir).filePath(stem + QStringLiteral("_GapFilled.cadu")));
            if (gapFile.open(QIODevice::WriteOnly)) {
                gapFile.write(reinterpret_cast<const char*>(gapData), qint64(gapSize));
                gapFile.commit();
            }
        }
    }


    const QStringList names = slotNames(instrument_);
    const std::size_t minLines = quality_.empty() ? std::max<std::size_t>(10, times_.size() / 20) : 0;
    auto present = [&](int s) { return present_[std::size_t(s)] > minLines; };
    for (int s = 0; s < 6; ++s) {
        if (!present(s)) continue;
        const QString path = QDir(dir).filePath(QStringLiteral("%1_CH%2.png").arg(stem, names[s]));
        if (savePng(channel16(s), path)) written << path;
    }
    const int w = width_, h = int(times_.size());
    auto rgb = [&](int r, int g, int b, const QString& name, bool clean = false) {
        if (!present(r) || !present(g) || !present(b)) return;
        const QImage R = channel8(r, false, clean), G = r == g ? R : channel8(g, false, clean), B = channel8(b, false, clean);
        QImage out(w, h, QImage::Format_RGB32);
        if (out.isNull() || R.isNull() || G.isNull() || B.isNull()) return;
        for (int y = 0; y < h; ++y) {
            const uchar *pr = R.constScanLine(y), *pg = G.constScanLine(y), *pb = B.constScanLine(y);
            QRgb* o = reinterpret_cast<QRgb*>(out.scanLine(y));
            for (int x = 0; x < w; ++x) o[x] = qRgb(pr[x], pg[x], pb[x]);
        }
        const QString path = QDir(dir).filePath(QStringLiteral("%1_RGB_%2.png").arg(stem, name));
        if (savePng(out, path)) written << path;
    };
    rgb(1, 1, 0, QStringLiteral("221_FalseColour"));
    rgb(2, 1, 0, QStringLiteral("321_NaturalColour"));
    if (!quality_.empty()) {
        rgb(1, 1, 0, QStringLiteral("221_Despeckled"), true);
        const QString ir = QDir(dir).filePath(stem + QStringLiteral("_IR108_Despeckled.png"));
        if (savePng(channel8(4, true, true), ir)) written << ir;
        QSaveFile file(QDir(dir).filePath(stem + QStringLiteral("_LineQuality.csv")));
        if (file.open(QIODevice::WriteOnly)) {
            QTextStream csv(&file);
            csv << "row_1based,sync_errors_of_64,weak_bit_percent_ch125,display_pixels_changed_ch125,gap_before\n";
            for (std::size_t i = 0; i < quality_.size(); ++i) {
                const auto& q = quality_[i];
                csv << i + 1 << ',' << q.syncErrors << ',' << 100.0 * q.weakBits / (30 * width_)
                    << ',' << q.replaced << ',' << int(q.gap) << '\n';
            }
            csv.flush();
            file.commit();
        }
    }
    // 10.8 um, cold tops coloured.
    if (present(4)) {
        const QImage t = channel8(4, instrument_ != QLatin1String("AVHRR"));
        QImage out(w, h, QImage::Format_RGB32);
        const std::vector<std::pair<int, QColor>> table{{0, QColor(0, 0, 0)}, {170, QColor(225, 225, 225)},
            {185, QColor(80, 160, 230)}, {205, QColor(40, 200, 80)}, {220, QColor(240, 220, 40)},
            {235, QColor(240, 100, 30)}, {248, QColor(200, 20, 20)}, {255, QColor(255, 255, 255)}};
        for (int y = 0; y < h && !out.isNull(); ++y) {
            const uchar* a = t.constScanLine(y);
            QRgb* o = reinterpret_cast<QRgb*>(out.scanLine(y));
            for (int x = 0; x < w; ++x) o[x] = ramp(table, a[x]);
        }
        const QString pIr = QDir(dir).filePath(QStringLiteral("%1_IR108_Grey.png").arg(stem));
        if (savePng(t, pIr)) written << pIr;
        const QString pEn = QDir(dir).filePath(QStringLiteral("%1_IR108_Enhanced.png").arg(stem));
        if (!out.isNull() && savePng(out, pEn)) written << pEn;
    }
    // Night / any time: 3.7 um, 10.8 um, 12 um (inverted) -- fog and low cloud stand out.
    if (present(3) && present(4) && present(5)) {
        const QImage a = channel8(3, instrument_ != QLatin1String("AVHRR")), b = channel8(4, instrument_ != QLatin1String("AVHRR")), c = channel8(5, instrument_ != QLatin1String("AVHRR"));
        QImage out(w, h, QImage::Format_RGB32);
        for (int y = 0; y < h && !out.isNull(); ++y) {
            const uchar *pa = a.constScanLine(y), *pb = b.constScanLine(y), *pc = c.constScanLine(y);
            QRgb* o = reinterpret_cast<QRgb*>(out.scanLine(y));
            for (int x = 0; x < w; ++x) o[x] = qRgb(pa[x], pb[x], pc[x]);
        }
        const QString p = QDir(dir).filePath(QStringLiteral("%1_RGB_IR_FalseColour.png").arg(stem));
        if (!out.isNull() && savePng(out, p)) written << p;
    }
    return written;
}

// =============================================================================================
// AvhrrReader
void AvhrrReader::feed(const std::uint8_t* cadu, Imager& imager) {
    imager.addCadu(cadu, 1024);
    const int vcid = cadu[5] & 0x3F;
    scid_ = ((cadu[4] & 0x3F) << 2) | (cadu[5] >> 6);
    if (vcid != 9) return;
    for (auto& p : vc9_.feed(cadu)) {
        if (p.apid != 103 && p.apid != 104) continue;
        if (p.bytes.size() < 6 + 12960) continue;
        const std::uint8_t* pl = p.bytes.data() + 6;
        // 10-bit words from data field byte 14 on
        std::array<std::uint16_t, 12944 * 8 / 10> words;
        for (std::size_t w = 0; w < words.size(); ++w) {
            const std::size_t bit = w * 10;
            const std::size_t byte = 14 + bit / 8;
            const int shift = int(bit % 8);
            const std::uint32_t v = (std::uint32_t(pl[byte]) << 16) | (std::uint32_t(pl[byte + 1]) << 8) | pl[byte + 2];
            words[w] = std::uint16_t((v >> (14 - shift)) & 0x3FF);
        }
        std::array<std::array<std::uint16_t, 2048>, 5> ch;
        for (int c = 0; c < 5; ++c) {
            for (int i = 0; i < 2048; ++i) ch[std::size_t(c)][std::size_t(i)] = words[std::size_t(55 + c + i * 5)];
        }
        std::array<const std::uint16_t*, 6> slotPtr{};
        const bool ch3a = p.apid == 103;
        slotPtr[0] = ch[0].data();
        slotPtr[1] = ch[1].data();
        slotPtr[ch3a ? 2 : 3] = ch[2].data();
        slotPtr[4] = ch[3].data();
        slotPtr[5] = ch[4].data();
        const int days = (pl[0] << 8) | pl[1];
        const std::uint32_t ms = (std::uint32_t(pl[2]) << 24) | (std::uint32_t(pl[3]) << 16) | (std::uint32_t(pl[4]) << 8) | pl[5];
        const double t = (10957.0 + days) * 86400.0 + ms / 1000.0;
        imager.addLine(slotPtr, t);
        ++lines_;
    }
}

// =============================================================================================
// MeteorDemod
void MeteorDemod::configure(double sampleRate, double bitRate) {
    fs_ = sampleRate;
    rb_ = bitRate;
    T_ = fs_ / rb_;
    // Average phase error across short blocks to reject the Manchester transitions.
    const double zeta = 0.707, bn = 850.0 / fs_;
    const double wn = 2.0 * bn / (zeta + 1.0 / (4.0 * zeta));
    kp_ = 2.0 * zeta * wn;
    ki_ = wn * wn;

    // A band-limited Manchester pulse. Smoothing the two half-bit rectangles
    // accounts for the rounded transitions observed in the 3 MS/s downlink.
    radius_ = int(std::ceil(0.85 * T_));
    const int count = 2 * radius_ + 1;
    taps_.resize(phases_ * count);
    for (int p = 0; p < phases_; ++p) {
        auto* taps = taps_.data() + p * count;
        double dc = 0.0;
        for (int i = -radius_; i <= radius_; ++i) {
            const double u = (i - double(p) / phases_) / T_;
            const double scale = 0.08 * std::sqrt(2.0);
            taps[i + radius_] = float(0.5 * (std::erf((u + 0.5) / scale) +
                std::erf((u - 0.5) / scale) - 2.0 * std::erf(u / scale)));
            dc += taps[i + radius_];
        }
        // Reject the residual carrier even for non-integer samples per bit.
        for (int i = 0; i < count; ++i) taps[i] -= float(dc / count);
    }
    tKp_ = 0.00055;
    tKi_ = 0.00000025;
    acqLength_ = std::size_t(1) << 16;
    while (double(acqLength_) / fs_ < 0.02) acqLength_ <<= 1;
    reset();
}

void MeteorDemod::reset() {
    phase_ = freq_ = 0.0;
    amp_ = 0.0;
    pow_ = 0.0;
    history_.clear();
    next_ = 0.0;
    period_ = T_;
    yAvg_ = 1.0;
    yVar_ = 1.0;
    eOn_ = 1.0;
    eHalf_ = 0.5;
    halfStep_ = 0;
    halfBad_ = 0;
    lock_ = 0.0;
    snrDb_ = 0.0;
    acquiring_ = true;
    acqBuf_.clear();
    acquisitions_ = 0;
}

void MeteorDemod::reacquire() {
    const int count = acquisitions_;
    reset();
    acquisitions_ = count;
}

void MeteorDemod::acquire() {
    // The residual carrier is a clean line (Manchester leaves nothing at DC): average a few FFTs and
    // take the strongest bin within the search span, refined by a parabola through its neighbours.
    const std::size_t n = 1u << 15;
    std::vector<double> mag(n, 0.0);
    std::vector<std::complex<double>> a(n);
    int blocks = 0;
    for (std::size_t at = 0; at + n <= acqBuf_.size(); at += n) {
        for (std::size_t i = 0; i < n; ++i) {
            const double w = 0.5 - 0.5 * std::cos(kTwoPi * double(i) / double(n));
            a[i] = std::complex<double>(acqBuf_[at + i]) * w;
        }
        fft(a);
        for (std::size_t i = 0; i < n; ++i) mag[i] += std::norm(a[i]);
        ++blocks;
    }
    if (blocks == 0) return;
    const long span = long(std::min(searchHz_, 0.45 * fs_) / fs_ * double(n));
    long best = 0;
    double bestV = -1.0;
    for (long k = -span; k <= span; ++k) {
        const std::size_t i = std::size_t((k + long(n)) % long(n));
        if (mag[i] > bestV) { bestV = mag[i]; best = k; }
    }
    auto m = [&](long k) { return mag[std::size_t((k + long(n)) % long(n))]; };
    const double l = m(best - 1), c = m(best), r = m(best + 1);
    const double den = l - 2.0 * c + r;
    const double frac = std::fabs(den) > 1e-30 ? 0.5 * (l - r) / den : 0.0;
    freq_ = kTwoPi * (double(best) + std::clamp(frac, -0.5, 0.5)) / double(n);
    std::complex<double> carrier{};
    const auto step = std::polar(1.0, -freq_);
    std::complex<double> osc{1.0, 0.0};
    for (std::size_t i = 0; i < 2048; ++i) {
        carrier += std::complex<double>(acqBuf_[i]) * osc;
        osc *= step;
    }
    phase_ = std::arg(carrier);
    double p = 0.0;
    for (const auto& z : acqBuf_) p += std::norm(z);
    pow_ = p / double(acqBuf_.size());
    amp_ = std::sqrt(pow_) * 0.5;
    acquiring_ = false;
    ++acquisitions_;
}

void MeteorDemod::process(const std::vector<std::complex<float>>& iq, std::vector<float>& soft,
                          std::vector<std::complex<float>>* constellation) {
    if (acquiring_) {
        acqBuf_.insert(acqBuf_.end(), iq.begin(), iq.end());
        if (acqBuf_.size() < acqLength_) return;
        acquire();
        std::vector<std::complex<float>> buf;
        buf.swap(acqBuf_);
        // Bit-clock phase: the one that gives the most energy out of the matched filter on the
        // acquisition block (the carrier loop is run over it first).
        runSamples(buf.data(), buf.size(), soft, constellation);
        return;
    }
    runSamples(iq.data(), iq.size(), soft, constellation);
}

void MeteorDemod::runSamples(const std::complex<float>* x, std::size_t n, std::vector<float>& soft,
                             std::vector<std::complex<float>>* constellation) {
    // Recursive mixer within a short block. Re-anchor it at each loop update
    // so that oscillator roundoff never accumulates across blocks.
    history_.reserve(history_.size() + n);
    for (std::size_t at = 0; at < n; at += 32) {
        const std::size_t count = std::min<std::size_t>(32, n - at);
        auto osc = std::polar(1.0, -phase_);
        const auto step = std::polar(1.0, -freq_);
        std::complex<double> mean{};
        double power = 0.0;
        for (std::size_t j = 0; j < count; ++j) {
            const auto z = std::complex<double>(x[at + j]) * osc;
            osc *= step;
            mean += z;
            power += std::norm(z);
            history_.emplace_back(float(z.imag()), float(z.real()));
        }
        const double dt = double(count);
        pow_ += 1e-4 * (power - dt * pow_);
        amp_ += 2e-4 * (mean.real() - dt * amp_);
        const double scale = std::max(std::abs(amp_), 0.10 * std::sqrt(pow_) + 1e-12);
        const double error = std::clamp(mean.imag() / scale, -dt, dt);
        phase_ += freq_ * dt + kp_ * error;
        freq_ += ki_ * error;
        phase_ = std::remainder(phase_, kTwoPi);
    }

    const int count = 2 * radius_ + 1;
    auto matched = [&](double t) {
        const int i = int(t);
        const int p = std::min(phases_ - 1, int((t - i) * phases_));
        const auto* x0 = history_.data() + i - radius_;
        const auto* taps = taps_.data() + p * count;
        std::complex<float> z{};
        for (int j = 0; j < count; ++j) z += x0[j] * taps[j];
        return z;
    };
    const double delta = 0.12 * T_;
    const double margin = std::max(delta, 0.55 * T_);
    const double end = double(history_.size()) - radius_ - margin;
    if (next_ == 0.0) {
        double best = -1.0;
        for (int p = 0; p < 32; ++p) {
            const double first = radius_ + delta + T_ * p / 32.0;
            double score = 0.0;
            for (double t = first; t < std::min(end, first + 4000.0 * T_); t += T_)
                score += std::abs(matched(t).real());
            if (score > best) { best = score; next_ = first; }
        }
        yAvg_ = std::max(1e-9, best / 4000.0);
        eOn_ = yAvg_ * yAvg_;
        eHalf_ = 0.5 * eOn_;
        halfStep_ = 0;
        halfBad_ = 0;
    }
    soft.reserve(soft.size() + std::size_t(n / T_) + 1);
    while (next_ < end) {
        const auto z = matched(next_);
        const double y = z.real();
        const double ay = std::abs(y);
        yAvg_ += 0.002 * (ay - yAvg_);
        yVar_ += 0.002 * ((ay - yAvg_) * (ay - yAvg_) - yVar_);
        const double gain = 1.0 / std::max(yAvg_, 1e-9);
        // Early/late gradient of the matched pulse, with limited influence
        // from near-zero decisions and impulsive interference.
        const double slope = matched(next_ + delta).real() - matched(next_ - delta).real();
        const double error = std::clamp(slope * gain * std::clamp(y * gain, -1.0, 1.0), -2.0, 2.0);
        // Detect Manchester half-bit (+-0.5 T) false lock: on the true bit centre every bit has full
        // energy while half a bit away only same-bit pairs do (~0.5x). When half-bit energy stays
        // consistently higher than on-time energy, jump half a bit forward to snap back to true lock.
        bool halfFlip = false;
        if ((++halfStep_ & 3u) == 0u) {
            const double yHalf = matched(next_ + 0.5 * period_).real();
            eOn_ += 0.004 * (y * y - eOn_);
            eHalf_ += 0.004 * (yHalf * yHalf - eHalf_);
            if (eHalf_ > 1.25 * eOn_) {
                if (++halfBad_ >= 128) {
                    halfFlip = true;
                    std::swap(eOn_, eHalf_);
                    halfBad_ = 0;
                }
            } else {
                halfBad_ = 0;
            }
        }
        period_ = std::clamp(period_ + tKi_ * error * T_, T_ * 0.999, T_ * 1.001);
        next_ += period_ + tKp_ * error * T_ + (halfFlip ? 0.5 * period_ : 0.0);
        soft.push_back(float(y * gain));
        if (constellation && constellation->size() < 4096)
            constellation->emplace_back(float(y * gain), float(z.imag() * gain));
    }
    const auto drop = std::size_t(std::max(0.0, next_ - radius_ - delta - 1.0));
    if (drop > 0) {
        history_.erase(history_.begin(), history_.begin() + drop);
        next_ -= double(drop);
    }
    const double snr = yAvg_ * yAvg_ / std::max(yVar_, 1e-12);
    snrDb_ = 10.0 * std::log10(std::max(snr, 1e-6));
    lock_ = std::clamp((snrDb_ - 3.0) / 10.0, 0.0, 1.0);
}

// =============================================================================================
// MeteorDeframer
namespace {
constexpr std::uint32_t kAsm = 0x1ACFFC1Du;
constexpr int kFrameBits = 8192;
}

void MeteorDeframer::reset() {
    bits_.clear();
    inverted_ = locked_ = gap_ = false;
    misses_ = 0;
    frames_ = flywheel_ = markerErrors_ = losses_ = 0;
}

std::vector<MeteorDeframer::Frame> MeteorDeframer::feed(const std::vector<float>& soft) {
    std::vector<Frame> out;
    bits_.insert(bits_.end(), soft.begin(), soft.end());
    auto marker = [&](std::size_t pos) {
        std::uint32_t word = 0;
        for (int i = 0; i < 32; ++i) word = (word << 1) | (bits_[pos + i] > 0);
        return word;
    };
    // Normalised soft correlation. Clip spikes so one strong impulse cannot
    // decide the frame polarity or drown out the rest of the marker.
    auto score = [&](std::size_t pos) {
        float dot = 0, energy = 0;
        for (int i = 0; i < 32; ++i) {
            const float b = std::clamp(bits_[pos + i], -2.5f, 2.5f);
            dot += (kAsm & (0x80000000u >> i)) ? b : -b;
            energy += b * b;
        }
        return dot / std::sqrt(32 * energy + 1e-12f);
    };

    std::size_t pos = 0;
    while (bits_.size() - pos >= kFrameBits + 32) {
        if (!locked_) {
            // Check every offset, including candidates inside an earlier false
            // hit. Keep two frames of lookahead for weak-signal confirmation.
            if (bits_.size() - pos < 2 * kFrameBits + 32) break;
            auto word = marker(pos);
            while (bits_.size() - pos >= 2 * kFrameBits + 32) {
                const int errors = std::popcount(word ^ kAsm);
                if (errors <= 8 || errors >= 24) {
                    const float sign = errors >= 24 ? -1.f : 1.f;
                    const float a = score(pos) * sign;
                    const float b = score(pos + kFrameBits) * sign;
                    if (a > 0.38f && b > 0.32f) {
                        const float c = score(pos + 2 * kFrameBits) * sign;
                        if (a + b > 1.65f || (c > 0.32f && a + b + c > 1.87f)) {
                            inverted_ = sign < 0;
                            locked_ = true;
                            misses_ = 0;
                            break;
                        }
                    }
                }
                word = (word << 1) | (bits_[pos + 32] > 0);
                ++pos;
            }
            if (!locked_) break;
        }
        const auto next = pos + kFrameBits;
        const float confidence = score(next) * (inverted_ ? -1.f : 1.f);
        if (confidence < 0.35f) {
            if (++misses_ > 4) {
                ++losses_;
                gap_ = true;
                locked_ = false;
                ++pos;
                continue;
            }
            ++flywheel_;
        } else {
            misses_ = 0;
        }
        markerErrors_ += std::popcount(marker(next) ^ (inverted_ ? ~kAsm : kAsm));
        auto& frame = out.emplace_back();
        frame.discontinuity = gap_;
        gap_ = false;
        for (int i = 0; i < 4; ++i) frame.bytes[i] = std::uint8_t(kAsm >> (24 - 8 * i));
        for (int i = 32; i < kFrameBits; ++i) {
            if (std::abs(bits_[pos + i]) < 0.70f)
                frame.weak[i / 8] |= std::uint8_t(0x80u >> (i % 8));
            if ((bits_[pos + i] > 0) != inverted_)
                frame.bytes[i / 8] |= std::uint8_t(0x80u >> (i % 8));
        }
        ++frames_;
        pos = next;
    }
    bits_.erase(bits_.begin(), bits_.begin() + pos);
    return out;
}

// =============================================================================================
// MsuMrReader
namespace {
constexpr std::uint64_t kMsuSync = 0x0218A7A392DD9ABFull;
constexpr std::size_t kLineBits = 11850 * 8;
}


void MsuMrReader::reset() {
    weakBits_.clear();
    bitSpans_.clear();
    gap_ = false;
    bits_.clear();
    pos_ = 0;
    locked_ = false;
    misses_ = 0;
    lines_ = 0;
    referenceTime_ = 0.0;
    serialVotes_ = {};
    lastTime_ = 0.0;
}

int MsuMrReader::serial() const {
    int best = -1, votes = 0;
    for (int i = 0; i < 16; ++i)
        if (serialVotes_[std::size_t(i)] > votes) { votes = serialVotes_[std::size_t(i)]; best = i; }
    return best;
}

void MsuMrReader::feedFrame(const MeteorDeframer::Frame& frame, Imager& imager, const QDateTime& referenceUtc) {
    const std::size_t caduFrameByteOffset = imager.caduSize();
    imager.addCadu(frame.bytes.data(), frame.bytes.size());
    if (referenceTime_ == 0.0) {
        const auto reference = referenceUtc.isValid() ? referenceUtc : QDateTime::currentDateTimeUtc();
        referenceTime_ = double(reference.toSecsSinceEpoch());
    }
    if (frame.discontinuity) {
        gap_ = true;
        weakBits_.clear();
        bitSpans_.clear();
        // A partial scan must not be joined to data from a later lock.
        bits_.clear();
        pos_ = 0;
        locked_ = false;
        lastTime_ = 0;
    }
    static const int kStart[4] = {22, 278, 534, 790};
    static const int kLen[4] = {238, 238, 238, 234};
    for (int part = 0; part < 4; ++part) {
        bitSpans_.push_back({(caduFrameByteOffset + std::size_t(kStart[part])) * 8,
                             std::uint32_t(kLen[part] * 8)});
        for (int i = 0; i < kLen[part]; ++i) {
            const auto index = kStart[part] + i;
            for (int b = 7; b >= 0; --b) {
                bits_.push_back((frame.bytes[index] >> b) & 1u);
                weakBits_.push_back((frame.weak[index] >> b) & 1u);
            }
        }
    }
    auto syncErrors = [&](std::size_t at) {
        std::uint64_t r = 0;
        for (int i = 0; i < 64; ++i) r = (r << 1) | bits_[at + std::size_t(i)];
        return std::popcount(r ^ kMsuSync);
    };
    // Weight disagreements on reliable bits twice as heavily. Combining
    // two 64-bit markers at the exact scan period rejects random matches.
    auto reliableErrors = [&](std::size_t at) {
        int errors = 0;
        for (int i = 0; i < 64; ++i) {
            const auto expected = (kMsuSync >> (63 - i)) & 1u;
            if (!weakBits_[at + i] && bits_[at + i] != expected) ++errors;
        }
        return errors;
    };
    auto paired = [&](std::size_t at, int errors) {
        if (errors > 16) return false;
        const int total = errors + syncErrors(at + kLineBits);
        return total <= 28 && total + reliableErrors(at) + reliableErrors(at + kLineBits) <= 34;
    };
    for (;;) {
        if (!locked_) {
            if (bits_.size() < pos_ + kLineBits + 64) break;
            std::uint64_t r = 0;
            std::size_t i = pos_;
            for (int k = 0; k < 64; ++k) r = (r << 1) | bits_[i + std::size_t(k)];
            bool found = false;
            for (;;) {
                const int errors = std::popcount(r ^ kMsuSync);
                // A damaged line header needs an independent marker exactly one scan later.
                if (errors <= 6 || paired(i, errors)) {
                    found = true;
                    break;
                }
                if (i + kLineBits + 64 >= bits_.size()) break;
                r = (r << 1) | bits_[i + 64];
                ++i;
            }
            pos_ = i;
            if (!found) break;
            locked_ = true;
            misses_ = 0;
        }
        if (bits_.size() < pos_ + kLineBits + 64) break;
        // const int errors = syncErrors(pos_);
        // if (errors > 13 && !paired(pos_, errors)) {
        //     // Marker damaged: keep the line only when the next marker is where it should be;
        //     // otherwise the stream slipped (frames lost upstream) and the line is not whole.
        //     if (++misses_ > 3 || syncErrors(pos_ + kLineBits) > 12) {
        //         locked_ = false;
        //         gap_ = true;
        //         ++pos_;
        //         continue;
        //     }
        // } else {
        //     misses_ = 0;
        // }
        const int errors = syncErrors(pos_);
        const int relErrors = reliableErrors(pos_);
        if (relErrors > 5 && errors > 13 && !paired(pos_, errors)) {
            // Marker damaged even on reliable bits: keep the line only when the next marker is where it should be;
            // otherwise the stream slipped (frames lost upstream) and the line is not whole.
            if (++misses_ > 4 || (reliableErrors(pos_ + kLineBits) > 5 && syncErrors(pos_ + kLineBits) > 12)) {
                locked_ = false;
                gap_ = true;
                ++pos_;
                continue;
            }
        } else {
            misses_ = 0;
        }
        std::vector<std::uint8_t> line(11850, 0);
        for (std::size_t k = 0; k < kLineBits; ++k)
            if (bits_[pos_ + k]) line[k / 8] |= std::uint8_t(0x80u >> (k % 8));
        takeLine(line, imager, errors);
        gap_ = false;
        pos_ += kLineBits;
    }
    if (pos_ > 4 * kLineBits) {
        const std::size_t drop = pos_ - kLineBits / 4;
        bits_.erase(bits_.begin(), bits_.begin() + long(drop));
        weakBits_.erase(weakBits_.begin(), weakBits_.begin() + long(drop));
        std::size_t rem = drop;
        while (rem > 0 && !bitSpans_.empty()) {
            if (bitSpans_.front().length <= rem) {
                rem -= bitSpans_.front().length;
                bitSpans_.pop_front();
            } else {
                bitSpans_.front().caduBit += rem;
                bitSpans_.front().length -= std::uint32_t(rem);
                rem = 0;
            }
        }
        pos_ -= drop;
    }
}

void MsuMrReader::takeLine(const std::vector<std::uint8_t>& b, Imager& imager, int syncErrors) {
    std::array<std::vector<std::uint16_t>, 6> weak;
    for (std::size_t k = 0; k < displaySlots.size(); ++k) {
        weak[k].resize(1572);
        for (int x = 0; x < 1572; ++x) {
            const auto at = pos_ + (50 + (x / 4) * 30 + displaySlots[k] * 5) * 8 + (x % 4) * 10;
            for (int j = 0; j < 10; ++j)
                weak[k][x] |= std::uint16_t(weakBits_[at + j] << (9 - j));
        }
    }
    std::array<std::array<std::uint16_t, 1572>, 6> ch;
    std::array<const std::uint16_t*, 6> slotPtr{};
    for (int c = 0; c < 6; ++c) {
        auto& v = ch[std::size_t(c)];
        for (int g = 0; g < 393; ++g) {
            const std::size_t p = std::size_t(50 + g * 30 + c * 5);
            const std::uint64_t w = (std::uint64_t(b[p]) << 32) | (std::uint64_t(b[p + 1]) << 24) |
                                    (std::uint64_t(b[p + 2]) << 16) | (std::uint64_t(b[p + 3]) << 8) | b[p + 4];
            v[std::size_t(g * 4 + 0)] = std::uint16_t((w >> 30) & 0x3FF);
            v[std::size_t(g * 4 + 1)] = std::uint16_t((w >> 20) & 0x3FF);
            v[std::size_t(g * 4 + 2)] = std::uint16_t((w >> 10) & 0x3FF);
            v[std::size_t(g * 4 + 3)] = std::uint16_t(w & 0x3FF);
        }
        slotPtr[std::size_t(c)] = v.data();
    }
    // The downlink carries Moscow time of day only. Choose the UTC day
    // closest to the recording start, also across Moscow and UTC midnight.
    double t = 0.0;
    if (b[8] < 24 && b[9] < 60 && b[10] < 60) {
        const double sod = b[8] * 3600.0 + b[9] * 60.0 + b[10] + b[11] / 255.0 - 3 * 3600.0;
        t = std::round((referenceTime_ - sod) / 86400.0) * 86400.0 + sod;
    }
    std::vector<Imager::CaduBitSpan> lineSpans;
    lineSpans.reserve(52);
    std::size_t skip = pos_;
    std::size_t need = kLineBits;
    std::uint32_t lineBit = 0;
    for (const auto& s : bitSpans_) {
        if (skip >= s.length) {
            skip -= s.length;
            continue;
        }
        const std::size_t avail = s.length - skip;
        const std::uint32_t take = std::uint32_t(std::min<std::size_t>(avail, need));
        lineSpans.push_back({s.caduBit + skip, lineBit, take});
        skip = 0;
        lineBit += take;
        need -= take;
        if (need == 0) break;
    }
    std::array<std::uint8_t, 50> headerWeak{};
    for (std::size_t byteIdx = 0; byteIdx < 50; ++byteIdx) {
        std::uint8_t mask = 0;
        for (int bit = 0; bit < 8; ++bit)
            mask = std::uint8_t((mask << 1) | (weakBits_[pos_ + byteIdx * 8 + std::size_t(bit)] & 1u));
        headerWeak[byteIdx] = mask;
    }
    imager.addMeteorLine(slotPtr, t, weak, syncErrors, gap_, lineSpans, headerWeak);
    ++serialVotes_[std::size_t(b[12] >> 4)];
    lastTime_ = t;
    ++lines_;
}


// =============================================================================================
// composeRgb
namespace {
struct Expr {
    // A small recursive-descent evaluator over whole images (each node yields one float per pixel).
    const QString& s;
    int i = 0;
    const std::map<QString, std::vector<float>>& ch;
    std::size_t n;
    QString error;
    QStringList known;
    Expr(const QString& src, const std::map<QString, std::vector<float>>& c, std::size_t count) : s(src), ch(c), n(count) {}
    void ws() { while (i < s.size() && s[i].isSpace()) ++i; }
    bool eat(QChar c) { ws(); if (i < s.size() && s[i] == c) { ++i; return true; } return false; }
    std::vector<float> fail(const QString& e) { if (error.isEmpty()) error = e; return std::vector<float>(n, 0.0f); }
    std::vector<float> expr() {
        auto a = term();
        for (;;) {
            if (eat('+')) { auto b = term(); for (std::size_t k = 0; k < n; ++k) a[k] += b[k]; }
            else if (eat('-')) { auto b = term(); for (std::size_t k = 0; k < n; ++k) a[k] -= b[k]; }
            else return a;
        }
    }
    std::vector<float> term() {
        auto a = unary();
        for (;;) {
            if (eat('*')) { auto b = unary(); for (std::size_t k = 0; k < n; ++k) a[k] *= b[k]; }
            else if (eat('/')) { auto b = unary(); for (std::size_t k = 0; k < n; ++k) a[k] = std::fabs(b[k]) > 1e-9f ? a[k] / b[k] : 0.0f; }
            else return a;
        }
    }
    std::vector<float> unary() {
        if (eat('-')) { auto a = unary(); for (auto& v : a) v = -v; return a; }
        if (eat('+')) return unary();
        return primary();
    }
    std::vector<std::vector<float>> args() {
        std::vector<std::vector<float>> a;
        if (!eat('(')) { fail(QStringLiteral("“(” expected after a function name")); return a; }
        if (eat(')')) return a;
        do { a.push_back(expr()); } while (eat(','));
        if (!eat(')')) fail(QStringLiteral("“)” missing"));
        return a;
    }
    std::vector<float> primary() {
        ws();
        if (eat('(')) { auto a = expr(); if (!eat(')')) return fail(QStringLiteral("“)” missing")); return a; }
        if (i < s.size() && (s[i].isDigit() || s[i] == '.')) {
            int j = i;
            while (j < s.size() && (s[j].isDigit() || s[j] == '.')) ++j;
            bool ok = false;
            const float v = s.mid(i, j - i).toFloat(&ok);
            i = j;
            if (!ok) return fail(QStringLiteral("bad number"));
            return std::vector<float>(n, v);
        }
        int j = i;
        while (j < s.size() && (s[j].isLetterOrNumber() || s[j] == '_')) ++j;
        if (j == i) return fail(QStringLiteral("unexpected “%1”").arg(i < s.size() ? QString(s[i]) : QStringLiteral("end")));
        const QString name = s.mid(i, j - i).toLower();
        i = j;
        auto it = ch.find(name);
        if (it != ch.end()) return it->second;
        if (name == QLatin1String("inv") || name == QLatin1String("abs") || name == QLatin1String("min") ||
            name == QLatin1String("max") || name == QLatin1String("clamp") || name == QLatin1String("pow")) {
            auto a = args();
            auto need = [&](std::size_t k) { return a.size() == k; };
            std::vector<float> r(n, 0.0f);
            if (name == QLatin1String("inv") && need(1)) for (std::size_t k = 0; k < n; ++k) r[k] = 1.0f - a[0][k];
            else if (name == QLatin1String("abs") && need(1)) for (std::size_t k = 0; k < n; ++k) r[k] = std::fabs(a[0][k]);
            else if (name == QLatin1String("min") && need(2)) for (std::size_t k = 0; k < n; ++k) r[k] = std::min(a[0][k], a[1][k]);
            else if (name == QLatin1String("max") && need(2)) for (std::size_t k = 0; k < n; ++k) r[k] = std::max(a[0][k], a[1][k]);
            else if (name == QLatin1String("pow") && need(2)) for (std::size_t k = 0; k < n; ++k) r[k] = std::pow(std::max(a[0][k], 0.0f), a[1][k]);
            else if (name == QLatin1String("clamp") && need(3)) for (std::size_t k = 0; k < n; ++k) r[k] = std::clamp(a[0][k], a[1][k], std::max(a[1][k], a[2][k]));
            else return fail(QStringLiteral("wrong number of arguments to %1()").arg(name));
            return r;
        }
        return fail(QStringLiteral("unknown channel “%1” (available: %2)").arg(name, known.join(QStringLiteral(", "))));
    }
};

std::vector<float> normalised(const QImage& src, const QSize& size) {
    QImage img = src.size() == size ? src : src.scaled(size, Qt::IgnoreAspectRatio, Qt::SmoothTransformation);
    std::vector<float> out(std::size_t(size.width()) * std::size_t(size.height()));
    if (img.format() == QImage::Format_Grayscale16) {
        for (int y = 0; y < size.height(); ++y) {
            const auto* r = reinterpret_cast<const quint16*>(img.constScanLine(y));
            for (int x = 0; x < size.width(); ++x) out[std::size_t(y) * size.width() + x] = r[x] / 65535.0f;
        }
        return out;
    }
    img = img.convertToFormat(QImage::Format_Grayscale8);
    for (int y = 0; y < size.height(); ++y) {
        const uchar* r = img.constScanLine(y);
        for (int x = 0; x < size.width(); ++x) out[std::size_t(y) * size.width() + x] = r[x] / 255.0f;
    }
    return out;
}
}  // namespace

QImage composeRgb(const QString& formula, const std::map<QString, QImage>& channels, bool stretch, QString* error) {
    auto setError = [&](const QString& e) { if (error) *error = e; return QImage(); };
    const QStringList parts = formula.split(QLatin1Char(','));
    // Split on top-level commas only (function arguments contain commas too).
    QStringList comps;
    {
        int depth = 0;
        QString cur;
        for (QChar c : formula) {
            if (c == '(') ++depth;
            if (c == ')') --depth;
            if (c == ',' && depth == 0) { comps << cur; cur.clear(); continue; }
            cur += c;
        }
        comps << cur;
    }
    (void)parts;
    if (comps.size() != 1 && comps.size() != 3)
        return setError(QStringLiteral("Write three expressions separated by commas (R, G, B), or one for a grey picture."));
    if (channels.empty()) return setError(QStringLiteral("This observation has no channel images."));
    // Only the channels the formula names are loaded.
    QSize size;
    std::map<QString, std::vector<float>> used;
    std::vector<std::pair<QString, const QImage*>> named;
    for (const auto& [name, img] : channels)
        if (formula.contains(QRegularExpression(QStringLiteral("\\b%1\\b").arg(QRegularExpression::escape(name)),
                                                QRegularExpression::CaseInsensitiveOption))) {
            named.emplace_back(name.toLower(), &img);
            if (img.width() * img.height() > size.width() * size.height()) size = img.size();
        }
    if (named.empty()) {
        QStringList known;
        for (const auto& [k, v] : channels) known << k;
        return setError(QStringLiteral("The formula names no channel of this observation (available: %1).").arg(known.join(QStringLiteral(", "))));
    }
    for (const auto& [name, img] : named) used[name] = normalised(*img, size);
    const std::size_t n = std::size_t(size.width()) * std::size_t(size.height());
    std::array<std::vector<float>, 3> rgb;
    for (int c = 0; c < int(comps.size()); ++c) {
        Expr e(comps[c], used, n);
        for (const auto& [k, v] : channels) e.known << k.toLower();
        rgb[std::size_t(c)] = e.expr();
        e.ws();
        if (e.error.isEmpty() && e.i < comps[c].size()) e.error = QStringLiteral("unexpected “%1”").arg(comps[c].mid(e.i).trimmed());
        if (!e.error.isEmpty()) return setError(QStringLiteral("Component %1: %2").arg(c + 1).arg(e.error));
    }
    if (comps.size() == 1) rgb[1] = rgb[2] = rgb[0];
    for (auto& v : rgb) {
        double lo = 0.0, hi = 1.0;
        if (stretch) {
            std::vector<float> sample;
            const std::size_t step = std::max<std::size_t>(1, n / 200000);
            for (std::size_t k = 0; k < n; k += step) sample.push_back(v[k]);
            std::sort(sample.begin(), sample.end());
            lo = sample[std::size_t(0.005 * double(sample.size() - 1))];
            hi = sample[std::size_t(0.995 * double(sample.size() - 1))];
            if (hi - lo < 1e-6) hi = lo + 1e-6;
        }
        const float a = float(lo), sc = float(1.0 / (hi - lo));
        for (auto& x : v) x = std::clamp((x - a) * sc, 0.0f, 1.0f);
    }
    QImage out(size, QImage::Format_RGB32);
    if (out.isNull()) return setError(QStringLiteral("Out of memory for a %1 × %2 picture.").arg(size.width()).arg(size.height()));
    for (int y = 0; y < size.height(); ++y) {
        QRgb* o = reinterpret_cast<QRgb*>(out.scanLine(y));
        const std::size_t row = std::size_t(y) * size.width();
        for (int x = 0; x < size.width(); ++x)
            o[x] = qRgb(int(rgb[0][row + x] * 255.0f + 0.5f), int(rgb[1][row + x] * 255.0f + 0.5f), int(rgb[2][row + x] * 255.0f + 0.5f));
    }
    if (error) error->clear();
    return out;
}

}  // namespace nadirstation::polar
