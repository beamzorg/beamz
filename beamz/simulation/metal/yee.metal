// Specialization constants are supplied by the compiled BeamZ program.
#include <metal_stdlib>
using namespace metal;
constant uint row = NX+1, plane = row*(NY+1), volume = plane*(NZ+1);

// Each derivative axis owns two transverse memories. Its low and high
// slabs are adjacent in storage; the middle of the domain has no state.
template<uint axis, uint low, uint high, uint length, uint base, uint profile>
inline bool slab(uint3 p, device const float4 *profiles, thread uint &index, thread float4 &c) {
    uint u = p[axis];
    if (u < low || (u >= length-high && u < length)) {
        uint j = u < low ? u : u - (length-high) + low;
        uint i;
        if (axis == 0) i = j + (low+high)*(p.y+(NY+1)*p.z);
        if (axis == 1) i = p.x + row*(j+(low+high)*p.z);
        if (axis == 2) i = p.x + row*p.y + plane*j;
        c = profiles[profile+j];
        index = base+i;
        return true;
    }
    return false;
}

template<uint axis, uint low, uint high, uint length, uint base, uint profile>
inline float2 correct(float2 d, uint3 p, device float2 *psi, device const float4 *profiles) {
    uint i;
    float4 c;
    if (slab<axis,low,high,length,base,profile>(p,profiles,i,c)) {
        // Round the drive product once, then accumulate the decayed memory.
        float2 next = fma(float2(c.y),psi[i],c.x*d);
        psi[i] = next;
        d = fma(d,float2(c.z),next);
    }
    return d;
}

#define STATE device float *fields [[buffer(0)]], device float2 *psi [[buffer(1)]], \
    device const float4 *profiles [[buffer(2)]], device const float *material [[buffer(3)]], \
    constant uint4 &args [[buffer(20)]]
inline uint3 origin(uint offset) {
    return uint3(offset % row, (offset / row) % (NY+1), offset / plane);
}

// Separate E and H volumes, each with three consecutive floats per site.
// packed_float3 has a 12-byte stride, unlike a padded Metal float3.
inline void update_magnetic(uint3 p, device float *fields, device float2 *psi,
    device const float4 *profiles) {
    uint i = p.x + row*p.y + plane*p.z;
    device packed_float3 *e = (device packed_float3 *)fields + i, *h = e + volume;
    float3 src = *e;
    float2 x = (e[p.x < NX ? 1 : 0].yz - src.yz)*INV;
    float2 y = (e[p.y < NY ? row : 0].zx - src.zx)*INV;
    float2 z = (e[p.z < NZ ? plane : 0].xy - src.xy)*INV;
    x = correct<HX>(x,p,psi,profiles);
    y = correct<HY>(y,p,psi,profiles);
    z = correct<HZ>(z,p,psi,profiles);
    float3 next = h->xyz - HM*(float3(y.x,z.x,x.x)-float3(z.y,x.y,y.y));
    *h = packed_float3(select(next, float3(0), bool3(MASK_HX,MASK_HY,MASK_HZ)));
}

template<uint length, bool lo, bool hi>
inline float2 wall(float2 diff, float2 current, float2 previous, uint u) {
    if (lo && u == 0) return current;
    if (hi && u == length) return -previous;
    return diff;
}

template<int stride, uint length, bool lo, bool hi>
inline int previous(uint u) {
    return u > 0 && (u < length || hi) ? -stride : 0;
}

#ifdef TAPE_STEPS
inline uint tape_slot(uint3 p, uint step) {
    uint3 q = p - uint3(TAPE_ORIGIN);
    uint3 n = uint3(TAPE_SHAPE);
    return all(q < n) ? q.x + n.x*(q.y + n.y*(q.z + n.z*(step % TAPE_STEPS))) : UINT_MAX;
}
#define TAPE_BUFFER , device packed_float3 *tape [[buffer(14)]]
#define TAPE_PARAM , device packed_float3 *tape, uint step
#define TAPE_ARGS(t) , tape, t
#else
#define TAPE_BUFFER
#define TAPE_PARAM
#define TAPE_ARGS(t)
#endif

inline void update_electric(uint3 p, device float *fields, device float2 *psi,
    device const float4 *profiles, device const float *material TAPE_PARAM) {
    uint i = p.x + row*p.y + plane*p.z;
    device packed_float3 *e = (device packed_float3 *)fields + i, *h = e + volume;
    float3 src = *h;
    float2 px = h[previous<1,NX,PEC_X>(p.x)].yz;
    float2 py = h[previous<row,NY,PEC_Y>(p.y)].zx;
    float2 pz = h[previous<plane,NZ,PEC_Z>(p.z)].xy;
    float2 x = wall<NX,PEC_X>(src.yz-px,src.yz,px,p.x)*INV;
    float2 y = wall<NY,PEC_Y>(src.zx-py,src.zx,py,p.y)*INV;
    float2 z = wall<NZ,PEC_Z>(src.xy-pz,src.xy,pz,p.z)*INV;
    x = correct<EX>(x,p,psi,profiles);
    y = correct<EY>(y,p,psi,profiles);
    z = correct<EZ>(z,p,psi,profiles);
    uint k = MATERIAL_INDEX;
    float3 scale = float3(material[k],material[k+MATERIAL_SIZE],material[k+2*MATERIAL_SIZE]);
    float3 curl = float3(y.x,z.x,x.x)-float3(z.y,x.y,y.y);
#ifdef TAPE_STEPS
    uint slot = tape_slot(p, step);
    if (slot != UINT_MAX) tape[slot] = packed_float3(curl);
#endif
    float3 next = e->xyz + scale*curl;
    *e = packed_float3(select(next, float3(0), bool3(MASK_EX,MASK_EY,MASK_EZ)));
}

kernel void magnetic(STATE, uint3 tid [[thread_position_in_grid]]) {
    update_magnetic(origin(args.y)+tid, fields, psi, profiles);
}

kernel void electric(STATE TAPE_BUFFER, uint3 tid [[thread_position_in_grid]]) {
    update_electric(origin(args.y)+tid, fields, psi, profiles, material TAPE_ARGS(args.x));
}

// A tile owns fixed coordinates q = p + t in the moving grid. Every
// cross-tile dependency belongs to a strictly earlier diagonal. Inactive
// lanes at the physical walls still participate in both barriers.
template<typename H, typename E>
inline void wavefront(uint4 args, uint4 tile, uint3 local, H advance_h, E advance_e) {
    if (args.x < tile.w) return; // Uniform for all lanes in the group.
    uint3 q = tile.xyz + local*uint3(SITES_X,1,1);
    for (uint t=0; t<args.z; ++t) {
        #pragma clang loop unroll(full)
        for (uint j=0; j<SITES_X; ++j) {
            uint3 p = q - t + uint3(j,0,0);
            if (all(p <= uint3(NX,NY,NZ))) advance_h(p, args.x+t);
        }
        threadgroup_barrier(mem_flags::mem_device);
        #pragma clang loop unroll(full)
        for (uint j=0; j<SITES_X; ++j) {
            uint3 p = q - t + uint3(j,0,0);
            if (all(p <= uint3(NX,NY,NZ))) advance_e(p, args.x+t);
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}

kernel void fused(STATE TAPE_BUFFER, device const uint4 *tiles [[buffer(13)]],
    uint3 local [[thread_position_in_threadgroup]], uint3 group [[threadgroup_position_in_grid]]) {
    wavefront(args, tiles[args.y+group.x], local,
        [=](uint3 p, uint step) { update_magnetic(p, fields, psi, profiles); },
        [=](uint3 p, uint step) { update_electric(p, fields, psi, profiles, material TAPE_ARGS(step)); });
}

// One thread owns all additive contributions at the same field address.
kernel void inject(device float *fields [[buffer(0)]], device const uint4 *groups [[buffer(4)]],
    device const uint2 *terms [[buffer(5)]], device const float *waves [[buffer(6)]],
    constant uint2 &args [[buffer(20)]], uint tid [[thread_position_in_grid]]) {
    uint4 g = groups[args.y+tid];
    float v = fields[g.x];
    for(uint i=g.y; i<g.z; ++i) {
        uint2 t = terms[i];
        v += as_type<float>(t.x)*waves[t.y+args.x];
    }
    fields[g.x] = v;
}

kernel void observe(device const float *fields [[buffer(0)]],
    device const uint4 *points [[buffer(7)]], device const uint2 *samples [[buffer(8)]],
    device const float *omega [[buffer(9)]], device float2 *dft [[buffer(10)]],
    device float *weights [[buffer(11)]], device const uint2 *bands [[buffer(12)]],
    constant uint2 &args [[buffer(20)]], uint tid [[thread_position_in_grid]],
    uint count [[threads_per_grid]]) {
    uint4 point = points[tid];
    float v = 0;
    for(uint i=point.x;i<point.y;++i) {
        uint2 s = samples[i];
        v += fields[s.x]*as_type<float>(s.y);
    }
    float time = T0 + float(args.x+1)*DT;
    uint2 band = bands[tid];
    for(uint f=0; f<band.x; ++f) {
        float theta = omega[point.w+f]*time;
        dft[point.z+band.y*f] += v*float2(cos(theta),sin(theta));
    }
    for (uint j=tid; j<args.y; j+=count) weights[j] += 1.f;
}

#ifdef TAPE_STEPS

// Transpose one CPML recurrence at the derivative site, before differencing.
// Adjacent cells read the same old memory. Only the owner writes the new one.
template<uint axis, uint low, uint high, uint length, uint base, uint profile>
inline float2 pull(float2 g, uint3 p, device const float4 *profiles,
                   device const float2 *old, device float2 *next) {
    float4 c;
    uint i;
    if (slab<axis,low,high,length,base,profile>(p,profiles,i,c)) {
        float2 total = old[i] + g;
        if (next) next[i] = c.y*total;
        g = fma(float2(c.z),g,c.x*total);
    }
    return g*INV;
}

inline float3 electric_bar(uint3 p, device const packed_float3 *e) {
    return select(e->xyz, float3(0), bool3(MASK_EX,MASK_EY,MASK_EZ));
}

// The transverse pair in a curl contributes (-v.y,v.x). Its transpose
// rotates the incoming pair the other way.
template<bool electric, uint axis, uint low, uint high, uint length, uint base, uint profile>
inline float2 difference(uint3 p, uint i, float3 center, device const packed_float3 *field,
                          device const float *material, device const float4 *profiles,
                          device const float2 *old, device float2 *next) {
    constexpr uint stride = axis == 0 ? 1 : (axis == 1 ? NX+1 : (NX+1)*(NY+1));
    constexpr uint a = (axis+1)%3, b = (axis+2)%3;
    uint u = p[axis];
    float2 g = float2(center[b],-center[a]);
    float2 here = pull<axis,low,high,length,base,profile>(g,p,profiles,old,next);
    // Outer backward differences are zero or masked by the PEC projection.
    if (electric ? u == 0 || u+1 == length : u == length) here = 0;
    float2 neighbor = 0;
    if (electric ? u+2 < length : u > 0) {
        uint j = electric ? i+stride : i-stride;
        p[axis] = electric ? u+1 : u-1;
        float3 v = electric ? electric_bar(p,field+j) : field[j].xyz;
        float2 other = float2(v[b],-v[a]);
        if (electric) other *= float2(material[j+b*volume],material[j+a*volume]);
        else other *= -HM;
        neighbor = pull<axis,low,high,length,base,profile>(other,p,profiles,old,nullptr);
    }
    return electric ? here-neighbor : neighbor-here;
}

#define REVERSE STATE, device float2 *scratch [[buffer(16)]]
#define GRAD device const packed_float3 *tape [[buffer(14)]], \
    device packed_float3 *gradient [[buffer(15)]]
#define HISTORY profiles, (step&1) ? scratch : psi, (step&1) ? psi : scratch
#define BAR_PARAMS uint3 p, uint step, device float *fields, device float2 *psi, \
    device const float4 *profiles, device const float *material, device float2 *scratch
#define BAR_ARGS fields, psi, profiles, material, scratch

inline void backward_h(BAR_PARAMS, device const packed_float3 *tape, device packed_float3 *gradient) {
    uint i = p.x + row*p.y + plane*p.z;
    device packed_float3 *e = (device packed_float3 *)fields;
    float3 bar = electric_bar(p,e+i);
    uint slot = tape_slot(p,TAPE_STOP-1-step);
    if (slot != UINT_MAX) gradient[i] = packed_float3(gradient[i].xyz + bar*tape[slot].xyz);
    float3 v = bar*float3(material[i],material[i+volume],material[i+2*volume]);
    float2 x = difference<true,EX>(p,i,v,e,material,HISTORY);
    float2 y = difference<true,EY>(p,i,v,e,material,HISTORY);
    float2 z = difference<true,EZ>(p,i,v,e,material,HISTORY);
    float3 h = e[volume+i].xyz + float3(y.y+z.x,z.y+x.x,x.y+y.x);
    e[volume+i] = packed_float3(select(h, float3(0), bool3(MASK_HX,MASK_HY,MASK_HZ)));
}

inline void backward_e(BAR_PARAMS) {
    uint i = p.x + row*p.y + plane*p.z;
    device packed_float3 *e = (device packed_float3 *)fields, *h = e+volume;
    float3 v = -HM*h[i].xyz;
    float2 x = difference<false,HX>(p,i,v,h,material,HISTORY);
    float2 y = difference<false,HY>(p,i,v,h,material,HISTORY);
    float2 z = difference<false,HZ>(p,i,v,h,material,HISTORY);
    e[i] = packed_float3(electric_bar(p,e+i) + float3(y.y+z.x,z.y+x.x,x.y+y.x));
}

kernel void reverse_h(REVERSE, GRAD, uint3 tid [[thread_position_in_grid]]) {
    backward_h(origin(args.y)+tid,args.x,BAR_ARGS,tape,gradient);
}

kernel void reverse_e(REVERSE, uint3 tid [[thread_position_in_grid]]) {
    backward_e(origin(args.y)+tid,args.x,BAR_ARGS);
}

kernel void reverse_fused(REVERSE, GRAD, device const uint4 *tiles [[buffer(13)]],
    uint3 local [[thread_position_in_threadgroup]], uint3 group [[threadgroup_position_in_grid]]) {
    wavefront(args, tiles[args.y+group.x], local,
        [=](uint3 p, uint step) { backward_h(p,step,BAR_ARGS,tape,gradient); },
        [=](uint3 p, uint step) { backward_e(p,step,BAR_ARGS); });
}

// One thread per sampled field address, including overlapping monitors.
kernel void reverse_dft(device float *fields [[buffer(0)]],
    device const uint4 *points [[buffer(7)]], device const float *omega [[buffer(9)]],
    device const float2 *dft [[buffer(10)]], device const uint2 *bands [[buffer(12)]],
    device const uint2 *groups [[buffer(17)]], device const uint2 *taps [[buffer(18)]],
    constant uint2 &args [[buffer(20)]], uint tid [[thread_position_in_grid]]) {
    float time = T0 + float(TAPE_STOP-args.x)*DT;
    uint2 group = groups[tid];
    float v = fields[group.x];
    for (uint j = tid ? groups[tid-1].y : 0; j < group.y; ++j) {
        uint2 tap = taps[j];
        uint4 point = points[tap.x];
        uint2 band = bands[tap.x];
        float sum = 0;
        for (uint f=0; f<band.x; ++f) {
            float theta = omega[point.w+f]*time;
            sum += dot(dft[point.z+band.y*f],float2(cos(theta),sin(theta)));
        }
        v += sum*as_type<float>(tap.y);
    }
    fields[group.x] = v;
}
#endif
