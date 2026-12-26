// swift tests/performance/metal_probe.swift
// Interior Yee stencil only. Fixed outer layer, unit spacing, homogeneous medium.
import Metal
let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
let source = """
#include <metal_stdlib>
using namespace metal;
kernel void phase(device float *a, device float *b, device float *c,
 device const float *x, device const float *y, device const float *z,
 constant int &s, uint3 p [[thread_position_in_grid]],
 uint3 n [[threads_per_grid]]) {
 if(any(p==0u)||any(p+1u==n)) return;
 int i=p.x+n.x*(p.y+n.y*p.z), j=s*int(n.x), k=j*int(n.y);
 a[i]-=0.5f*((z[i+j]-z[i])-(y[i+k]-y[i]));
 b[i]-=0.5f*((x[i+k]-x[i])-(z[i+s]-z[i]));
 c[i]-=0.5f*((y[i+s]-y[i])-(x[i+j]-x[i]));
}
"""
let library = try device.makeLibrary(source: source, options: nil)
let pipeline = try device.makeComputePipelineState(function: library.makeFunction(name:"phase")!)
for n in [128, 256] {
    let count = n*n*n
    let fields = (0..<6).map { _ in device.makeBuffer(length:4*count, options:.storageModeShared)! }
    fields[0].contents().assumingMemoryBound(to:Float.self)[count/2+n*n/2+n/2] = 1
    let steps = 32
    var rates = [Double]()
    for sample in 0...5 {
        let cmd = queue.makeCommandBuffer()!
        let encoder = cmd.makeComputeCommandEncoder()!
        encoder.setComputePipelineState(pipeline)
        for t in 0..<(2*steps) {
            var sign:Int32 = t%2 == 0 ? 1 : -1
            for i in 0..<6 {
                encoder.setBuffer(fields[(i+3*(1-t%2))%6],offset:0,index:i)
            }
            encoder.setBytes(&sign,length:4,index:6)
            encoder.dispatchThreads(MTLSize(width:n,height:n,depth:n),
                                    threadsPerThreadgroup:MTLSize(width:32,height:4,depth:2))
            encoder.memoryBarrier(scope:.buffers)
        }
        encoder.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        precondition(cmd.status == .completed)
        if sample > 0 {
            rates.append(Double(steps*count)*1e-9/(cmd.gpuEndTime-cmd.gpuStartTime))
        }
    }
    print(device.name,n,rates,"median GCUPS",rates.sorted()[2])
}
