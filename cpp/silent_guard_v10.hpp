#pragma once
// Silent Guard v10 C++17 decision mirror.
//
// Scope, stated plainly: this mirrors the v10 *decision invariant*
// (python/system_v10.py fuse_v10 / blue_allowed) on top of the v7
// classifier mirror (silent_guard_v7.hpp). It is not a port of the
// full Python pipeline (tracking, tag policy, IR rolling code,
// operator console remain Python simulation).
//
// BLUE invariant: BLUE iff tag_state == Authorized AND
// track_count >= 1 AND track_count == tag_count AND every counted
// tag is fresh/verified/bound. The v8/v9 Python flaw — BLUE for
// track_count=1, tag_count=0 with a stale authorized claim — is
// unreachable here, as are BLUE/LOG on malformed input (NaN or
// out-of-range score/evidence/health, negative counts): those
// fail safe to AMBER.
#include <cmath>
#include <string>

#include "silent_guard_v7.hpp"

namespace sg10 {

enum class TagState { Authorized, None, Ambiguous };

inline bool blue_allowed(TagState state, int track_count,
                         int tag_count, bool all_tags_bound_fresh) {
    return state == TagState::Authorized && track_count >= 1 &&
           track_count == tag_count && all_tags_bound_fresh;
}

// person_like: IR crossing classified person-like and healthy.
// fault: beam blocked/misaligned (never silent).
inline std::string fuse(double human_score, double evidence,
                        bool person_like, bool fault, TagState state,
                        int track_count, int tag_count,
                        bool all_tags_bound_fresh,
                        double health_weight = 1.0) {
    if (!std::isfinite(human_score) || human_score < 0.0 ||
        human_score > 1.0 || !std::isfinite(evidence) ||
        evidence < 0.0 || evidence > 1.0 ||
        !std::isfinite(health_weight) || health_weight < 0.0 ||
        health_weight > 1.0 || track_count < 0 || tag_count < 0) {
        return "AMBER";  // fail safe: BLUE/LOG unreachable
    }
    if (fault) return "AMBER";
    const bool counts_match =
        track_count >= 1 && track_count == tag_count;
    const bool mismatch =
        !counts_match &&
        (state != TagState::None || tag_count > 0);
    if (blue_allowed(state, track_count, tag_count,
                     all_tags_bound_fresh)) {
        return "BLUE";
    }
    if (human_score >= 0.96 && evidence >= 0.45) return "RED";
    if (person_like && health_weight >= 1.0 && human_score >= 0.84 &&
        evidence >= 0.58) {
        return "RED";
    }
    if (person_like && human_score >= 0.90 && evidence >= 0.48) {
        return "RED";
    }
    if (human_score >= 0.94 && evidence >= 0.55) return "RED";
    if (mismatch || state == TagState::Ambiguous ||
        (state == TagState::Authorized && !all_tags_bound_fresh)) {
        return "AMBER";  // inconsistent claim never suppresses
    }
    if ((person_like && human_score >= 0.72 && evidence >= 0.50) ||
        (human_score >= 0.85 && evidence >= 0.50)) {
        return "AMBER";
    }
    if ((person_like && human_score >= 0.65) || human_score >= 0.80) {
        return "WATCH";
    }
    return "LOG";
}

}  // namespace sg10
