#include <chrono>
#include <cstdio>
#include <limits>
#include "classifier.hpp"

int main() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const Features cases[] = {
        {45, 0.5, 0.6, 42, 6, 0.13},    // human
        {50, 0.3, 0.3, 38, 4, 0.36},    // animal
        {15, 0.9, 0.0, 72, 10, 0.09},   // vehicle
        {120, 0.1, 1.5, 30, 1, 0.8},    // unknown
        {45, 0.5, 0.6, nan, 6, nan},    // human, dropped features
    };
    for (const auto& f : cases) {
        Result r = classify(f);
        std::printf("%s %.3f\n", r.target.c_str(), r.confidence);
    }
    const int N = 2000000;
    double sink = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < N; ++i) sink += classify(cases[i % 5]).confidence;
    auto t1 = std::chrono::steady_clock::now();
    double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / N;
    std::printf("benchmark: %.0f ns/classification (sink=%.1f)\n", ns, sink);
    return 0;
}
