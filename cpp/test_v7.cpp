#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>
#include "silent_guard_v7.hpp"
int main(){
    const double nan=std::numeric_limits<double>::quiet_NaN();
    // parity vectors: python/system_v7.py parity_vectors()
    struct Case{sg7::Features f; double human;};
    Case cases[]={
        {{45,0.5,0.6,42,6,0.13},0.987727},
        {{50,0.3,0.3,38,4,0.36},0.007387},
        {{15,0.9,0.0,72,10,0.09},0.0},
        {{120,0.1,1.5,30,1,0.8},0.0},
        {{45,0.5,0.6,nan,6,nan},0.894967},
    };
    for(auto& c:cases){
        double h=sg7::posteriors(c.f)[0];
        std::fprintf(stderr,"human %.6f expected %.6f\n",h,c.human);
        assert(std::fabs(h-c.human)<1e-4);
    }
    assert(sg7::association(0,0,2,0,5,1,1,0.99,0.5)=="BLUE");
    assert(sg7::association(0,0,20,0,5,1,1,0.99,0.5)=="AMBER");
    assert(sg7::association(0,0,0,0,5,2,1,0.99,0.5)=="RED");
    assert(std::fabs(sg7::adaptive_gate(2.5,0.3)-6.17)<0.01);
    // calibration correction restores amplitude
    sg7::Calibration cal; cal.gain=2.0; cal.gain_sd=0.03;
    cal.sound_offset_db=5; cal.sound_sd_db=1;
    auto cf=sg7::correct({45,1.0,0.6,47,6,0.13},cal);
    assert(std::fabs(cf.amplitude-0.5)<1e-9);
    assert(std::fabs(cf.sound_db-42)<1e-9);
    double t=sg7::top2_human({{45,0.5,0.6,42,6,0.13},
                              {45,0.5,0.6,42,6,0.13},
                              {120,0.1,1.5,30,1,0.8}});
    assert(t>0.98);
    std::printf("all C++ v7 tests pass, top2=%.4f\n",t);
    return 0;
}
