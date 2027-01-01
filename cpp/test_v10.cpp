#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>
#include "silent_guard_v10.hpp"

int main() {
    using sg10::TagState;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    // regression: stale authorized claim, 1 track, 0 tags -> never BLUE
    assert(sg10::fuse(0.97, 0.85, true, false, TagState::Authorized,
                      1, 0, true) == "RED");
    assert(sg10::fuse(0.70, 0.60, false, false, TagState::Authorized,
                      1, 0, true) == "AMBER");
    // 0/0 and excess tags are not BLUE either
    assert(sg10::fuse(0.97, 0.85, true, false, TagState::Authorized,
                      0, 0, true) != "BLUE");
    assert(sg10::fuse(0.97, 0.85, true, false, TagState::Authorized,
                      1, 2, true) != "BLUE");
    // exact counts + bound fresh tags -> BLUE; unbound/stale -> not
    assert(sg10::fuse(0.97, 0.85, true, false, TagState::Authorized,
                      1, 1, true) == "BLUE");
    assert(sg10::fuse(0.97, 0.85, true, false, TagState::Authorized,
                      2, 2, true) == "BLUE");
    assert(sg10::fuse(0.97, 0.85, true, false, TagState::Authorized,
                      1, 1, false) != "BLUE");
    // tailgating: 2 tracks, 1 tag
    assert(sg10::fuse(0.97, 0.85, true, false, TagState::Authorized,
                      2, 1, true) == "RED");
    // malformed input fails safe to AMBER, never BLUE/LOG
    assert(sg10::fuse(nan, 0.85, true, false, TagState::Authorized,
                      1, 1, true) == "AMBER");
    assert(sg10::fuse(0.97, nan, true, false, TagState::None,
                      1, 0, true) == "AMBER");
    assert(sg10::fuse(1.5, 0.85, true, false, TagState::Authorized,
                      1, 1, true) == "AMBER");
    assert(sg10::fuse(0.97, 0.85, true, false, TagState::Authorized,
                      -1, -1, true) == "AMBER");
    // fault never silent; untagged corroborated crossing pages
    assert(sg10::fuse(0.10, 0.30, false, true, TagState::None,
                      1, 0, true) == "AMBER");
    assert(sg10::fuse(0.86, 0.85, true, false, TagState::None,
                      1, 0, true) == "RED");
    assert(sg10::fuse(0.50, 0.85, true, false, TagState::None,
                      1, 0, true) == "LOG");
    // v7 classifier mirror still reachable through v10 header
    assert(sg7::posteriors({45, 0.5, 0.6, 42, 6, 0.13})[0] > 0.98);
    std::printf("all C++ v10 tests pass\n");
    return 0;
}
