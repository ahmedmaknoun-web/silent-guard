#pragma once
// Silent Guard v7 C++17 mirror: robust posteriors (v4 sd multipliers),
// top-2 aggregation (v6), association decision (v6), calibration
// correction + uncertainty widening (v7). Parity vectors from
// python/system_v7.py parity_vectors() asserted in test_v7.cpp.
#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

namespace sg7 {
struct Features {
    double vibration_hz, amplitude, step_interval_s, sound_db,
           duration_s, step_cv;
};
struct Calibration {
    double gain = 1.0, gain_sd = 0.30;
    double sound_offset_db = 0.0, sound_sd_db = 6.0;
};
inline Features correct(const Features& f, const Calibration& c) {
    Features o = f;
    if (std::isfinite(o.amplitude))
        o.amplitude = std::min(1.0, std::max(0.0, o.amplitude / c.gain));
    if (std::isfinite(o.sound_db)) o.sound_db -= c.sound_offset_db;
    return o;
}
namespace detail {
// order log_hz amp continuous log_step sound log_dur log_cv
struct Proto { const char* name; double prior, mu[7], sd[7]; };
inline const std::array<Proto,4>& protos() {
    static const std::array<Proto,4> p = {{
        {"human",0.30,{std::log(42),0.48,0.05,std::log(0.58),44,std::log(6),std::log(0.14)},
                      {0.55,0.20,0.22,0.30,9,0.7,0.55}},
        {"animal",0.30,{std::log(38),0.30,0.08,std::log(0.34),39,std::log(4),std::log(0.34)},
                       {0.65,0.19,0.27,0.42,9,0.8,0.55}},
        {"vehicle",0.15,{std::log(16),0.78,0.92,std::log(0.9),68,std::log(11),std::log(0.10)},
                        {0.55,0.20,0.27,0.80,11,0.8,0.70}},
        {"unknown",0.25,{std::log(70),0.22,0.45,std::log(1.1),38,std::log(3),std::log(0.65)},
                        {0.95,0.20,0.50,0.90,13,1.1,0.75}},
    }};
    return p;
}
inline double sd_mult(int k){ return k==1?3.0:(k==3||k==6)?0.85:1.0; }
}  // namespace detail

// posteriors[human,animal,vehicle,unknown]; cal=nullptr -> robust only
inline std::array<double,4> posteriors(const Features& in,
                                       const Calibration* cal=nullptr) {
    Features f = cal ? correct(in,*cal) : in;
    double x[7]; bool have[7]={};
    if (std::isfinite(f.vibration_hz)&&f.vibration_hz>0){x[0]=std::log(f.vibration_hz);have[0]=true;}
    if (std::isfinite(f.amplitude)){x[1]=std::min(1.0,std::max(0.0,f.amplitude));have[1]=true;}
    if (std::isfinite(f.step_interval_s)){
        x[2]=f.step_interval_s==0?1.0:0.0;have[2]=true;
        if(f.step_interval_s>0){x[3]=std::log(f.step_interval_s);have[3]=true;}
    }
    if (std::isfinite(f.sound_db)){x[4]=f.sound_db;have[4]=true;}
    if (std::isfinite(f.duration_s)&&f.duration_s>0){x[5]=std::log(f.duration_s);have[5]=true;}
    if (std::isfinite(f.step_cv)&&f.step_cv>0){x[6]=std::log(f.step_cv);have[6]=true;}
    double logp[4], mx=-1e300;
    for(int c=0;c<4;++c){
        const auto& pr=detail::protos()[c];
        double lp=std::log(pr.prior);
        for(int k=0;k<7;++k) if(have[k]){
            double sd=pr.sd[k]*detail::sd_mult(k);
            if(cal&&k==1) sd=std::sqrt(sd*sd+std::pow(std::max(x[1],0.05)*cal->gain_sd,2));
            if(cal&&k==4) sd=std::sqrt(sd*sd+cal->sound_sd_db*cal->sound_sd_db);
            double z=(x[k]-pr.mu[k])/sd;
            lp+=-0.5*z*z-std::log(sd);
        }
        logp[c]=lp; mx=std::max(mx,lp);
    }
    std::array<double,4> post; double sum=0;
    for(int c=0;c<4;++c){post[c]=std::exp(logp[c]-mx);sum+=post[c];}
    for(auto& v:post) v/=sum;
    return post;
}
inline double top2_human(const std::vector<Features>& w,
                         const Calibration* cal=nullptr){
    std::vector<double> s;
    for(auto& f:w) s.push_back(posteriors(f,cal)[0]);
    std::sort(s.begin(),s.end(),std::greater<double>());
    size_t n=std::min<size_t>(2,s.size()); double t=0;
    for(size_t i=0;i<n;++i)t+=s[i];
    return n?t/n:0.0;
}
inline double adaptive_gate(double track_sigma,double tag_sigma,double k=2.45){
    return k*std::hypot(track_sigma,tag_sigma);
}
inline std::string association(double tag_x,double tag_y,double tr_x,double tr_y,
                               double gate,int n_tracks,int n_tags,
                               double score,double thr){
    if(score<thr) return "LOG";
    if(n_tags==0||n_tracks>n_tags) return "RED";
    double d=std::hypot(tag_x-tr_x,tag_y-tr_y);
    if(d<=gate&&n_tracks==n_tags) return "BLUE";
    return "AMBER";
}
}  // namespace sg7
