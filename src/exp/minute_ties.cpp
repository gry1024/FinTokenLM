// Confirm every exchange minute close against actual trades at its last timestamp.
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

template <typename T>
T field(const char*& p, const char* end) {
    T value{};
    const auto r = std::from_chars(p, end, value);
    if (r.ec != std::errc{} || r.ptr == end || *r.ptr != ',') {
        throw std::runtime_error("invalid trade record");
    }
    p = r.ptr + 1;
    return value;
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    std::ifstream f(argv[1], std::ios::binary);
    std::vector<double> close;
    for (double x; f.read(reinterpret_cast<char*>(&x), sizeof(x));) close.push_back(x);
    if (close.empty()) return 3;
    const long long start = std::stoll(argv[2]);
    std::vector<double> hit(close.size()), count(close.size()), ties(close.size());
    long long last = 0;
    char buffer[512];
    while (std::fgets(buffer, sizeof(buffer), stdin)) {
        if (!std::strncmp(buffer, "id,timestamp,price,volume,side", 29)) continue;
        const char* p = buffer;
        const char* end = buffer + std::strlen(buffer);
        field<long long>(p, end);
        const long long when = field<long long>(p, end);
        const double price = field<double>(p, end);
        const long long i = when / 60000 - start;
        if (i < 0 || i >= static_cast<long long>(close.size()) || when < last) return 4;
        if (when > last) {
            hit[i] = 0.0;
            ties[i] = 0.0;
        }
        hit[i] = std::max(hit[i], double(std::abs(price - close[i]) <= 1e-7));
        ++ties[i];
        ++count[i];
        last = when;
    }
    for (std::size_t i = 0; i < close.size(); ++i) {
        const double row[] = {hit[i], count[i], ties[i]};
        if (std::fwrite(row, sizeof(row[0]), 3, stdout) != 3) return 5;
    }
}

