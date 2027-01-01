#pragma once
// Silent Guard v2 core classifier (C++17). Probabilistic scorer mirroring
// python/silent_guard.py prototypes exactly; keep both in sync.
#include <array>
#include <cmath>
#include <string>

struct Features {
    double vibration_hz;
    double amplitude;        // 0..1
    double step_interval_s;  // 0 = continuous, NaN = unavailable
    double sound_db;
    double duration_s;
    double step_cv;          // cadence irregularity, NaN = unavailable
};

struct Result {
    std::string target;  // human | animal | vehicle | unknown
    double confidence;   // calibrated posterior 0..1
};

namespace sg_detail {
// feature order: log_hz, amp, continuous, log_step, sound, log_dur, log_cv
struct Proto { const char* name; double prior; double mu[7]; double sd[7]; };
inline const std::array<Proto, 4>& protos() {
    static const std::array<Proto, 4> p = {{
        {"human",   0.30, {std::log(42), 0.48, 0.05, std::log(0.58), 44, std::log(6),  std::log(0.14)},
                          {0.55, 0.20, 0.22, 0.30, 9, 0.7, 0.55}},
        {"animal",  0.30, {std::log(38), 0.30, 0.08, std::log(0.34), 39, std::log(4),  std::log(0.36)},
                          {0.65, 0.19, 0.27, 0.42, 9, 0.8, 0.55}},
        {"vehicle", 0.15, {std::log(16), 0.78, 0.92, std::log(0.9),  68, std::log(11), std::log(0.10)},
                          {0.55, 0.20, 0.27, 0.80, 11, 0.8, 0.70}},
        {"unknown", 0.25, {std::log(70), 0.22, 0.45, std::log(1.1),  38, std::log(3),  std::log(0.65)},
                          {0.95, 0.20, 0.50, 0.90, 13, 1.1, 0.75}},
    }};
    return p;
}
}  // namespace sg_detail

inline Result classify(const Features& f) {
    double x[7]; bool have[7] = {};
    if (!std::isnan(f.vibration_hz) && f.vibration_hz > 0) { x[0] = std::log(f.vibration_hz); have[0] = true; }
    if (!std::isnan(f.amplitude)) { x[1] = std::min(1.0, std::max(0.0, f.amplitude)); have[1] = true; }
    if (!std::isnan(f.step_interval_s)) {
        x[2] = f.step_interval_s == 0 ? 1.0 : 0.0; have[2] = true;
        if (f.step_interval_s > 0) { x[3] = std::log(f.step_interval_s); have[3] = true; }
    }
    if (!std::isnan(f.sound_db)) { x[4] = f.sound_db; have[4] = true; }
    if (!std::isnan(f.duration_s) && f.duration_s > 0) { x[5] = std::log(f.duration_s); have[5] = true; }
    if (!std::isnan(f.step_cv) && f.step_cv > 0) { x[6] = std::log(f.step_cv); have[6] = true; }

    double logp[4], mx = -1e300;
    for (int c = 0; c < 4; ++c) {
        const auto& pr = sg_detail::protos()[c];
        double lp = std::log(pr.prior);
        for (int k = 0; k < 7; ++k) if (have[k]) {
            double z = (x[k] - pr.mu[k]) / pr.sd[k];
            lp += -0.5 * z * z - std::log(pr.sd[k]);
        }
        logp[c] = lp;  // temperature 1.0, fitted on validation split
        mx = std::max(mx, lp);
    }
    double sum = 0, post[4];
    for (int c = 0; c < 4; ++c) { post[c] = std::exp(logp[c] - mx); sum += post[c]; }
    int best = 0;
    for (int c = 1; c < 4; ++c) if (post[c] > post[best]) best = c;
    return {sg_detail::protos()[best].name, post[best] / sum};
}
