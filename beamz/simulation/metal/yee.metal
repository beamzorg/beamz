// Specialization constants are supplied by the compiled BeamZ program.
#include <metal_stdlib>
using namespace metal;
constant uint row = NX+1, plane = row*(NY+1), volume = plane*(NZ+1);

// Each derivative axis owns two transverse memories. Its low and high
// slabs are adjacent in storage; the middle of the domain has no state.
template<uint axis, uint low, uint high, uint length, uint base, uint profile>
inline float2 correct(float2 d, uint3 p, device float2 *psi, device const float4 *profiles) {
    uint u = p[axis];
    if (u < low || (u >= length-high && u < length)) {
        uint j = u < low ? u : u - (length-high) + low;
        uint i;
        if (axis == 0) i = j + (low+high)*(p.y+(NY+1)*p.z);
        if (axis == 1) i = p.x + row*(j+(low+high)*p.z);
        if (axis == 2) i = p.x + row*p.y + plane*j;
        float4 c = profiles[profile+j];
        // Round the drive product once, then accumulate the decayed memory.
        float2 next = fma(float2(c.y),psi[base+i],c.x*d);
        psi[base+i] = next;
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

inline void update_electric(uint3 p, device float *fields, device float2 *psi,
    device const float4 *profiles, device const float *material) {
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
    float3 next = e->xyz + scale*(float3(y.x,z.x,x.x)-float3(z.y,x.y,y.y));
    *e = packed_float3(select(next, float3(0), bool3(MASK_EX,MASK_EY,MASK_EZ)));
}

kernel void magnetic(STATE, uint3 tid [[thread_position_in_grid]]) {
    update_magnetic(origin(args.y)+tid, fields, psi, profiles);
}

kernel void electric(STATE, uint3 tid [[thread_position_in_grid]]) {
    update_electric(origin(args.y)+tid, fields, psi, profiles, material);
}

// A tile owns fixed coordinates q = p + t in the moving grid. Every
// cross-tile dependency belongs to a strictly earlier diagonal. Inactive
// lanes at the physical walls still participate in both barriers.
kernel void fused(STATE, device const uint4 *tiles [[buffer(13)]],
    uint3 local [[thread_position_in_threadgroup]], uint3 group [[threadgroup_position_in_grid]]) {
    uint4 tile = tiles[args.y+group.x];
    if (args.x < tile.w) return; // Uniform for all lanes in the group.
    uint3 q = tile.xyz + local*uint3(SITES_X,1,1);
    for (uint t=0; t<args.z; ++t) {
        #pragma clang loop unroll(full)
        for (uint j=0; j<SITES_X; ++j) {
            uint3 p = q - t + uint3(j,0,0);
            if (all(p <= uint3(NX,NY,NZ))) update_magnetic(p, fields, psi, profiles);
        }
        threadgroup_barrier(mem_flags::mem_device);
        #pragma clang loop unroll(full)
        for (uint j=0; j<SITES_X; ++j) {
            uint3 p = q - t + uint3(j,0,0);
            if (all(p <= uint3(NX,NY,NZ))) update_electric(p, fields, psi, profiles, material);
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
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
