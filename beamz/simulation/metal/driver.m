// Small synchronous Metal bridge. Python owns the retained pipeline and buffer
// handles. No native object or pointer into a buffer escapes a simulation state.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

@interface BZMetalSolver : NSObject
@property(strong) id<MTLDevice> device;
@property(strong) id<MTLCommandQueue> queue;
@property(strong) NSArray<id<MTLComputePipelineState>> *pipelines;
@end
@implementation BZMetalSolver
@end

static void failure(char *error, NSString *message) {
    snprintf(error, 4096, "%s", message.UTF8String ?: "Metal operation failed");
}

uint64_t bz_working_set(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        return device.recommendedMaxWorkingSetSize;
    }
}

void *bz_compile(const char *source, char *error) {
    @autoreleasepool {
        BZMetalSolver *solver = [BZMetalSolver new];
        solver.device = MTLCreateSystemDefaultDevice();
        solver.queue = [solver.device newCommandQueue];
        if (!solver.queue) {
            failure(error, @"No Metal command queue available");
            return NULL;
        }
        NSError *err = nil;
        id<MTLLibrary> library = [solver.device newLibraryWithSource:
            [NSString stringWithUTF8String:source] options:nil error:&err];
        if (!library) {
            failure(error, err.localizedDescription);
            return NULL;
        }
        NSMutableArray *pipelines = [NSMutableArray array];
        NSArray *names = @[@"magnetic", @"electric", @"inject", @"observe", @"fused"];
        if ([library.functionNames containsObject:@"difference"])
            names = @[@"difference"];
        if ([library.functionNames containsObject:@"reverse_h"])
            names = [names arrayByAddingObjectsFromArray:@[@"reverse_h", @"reverse_e", @"reverse_dft", @"reverse_fused"]];
        for (NSString *name in names) {
            id<MTLFunction> fn = [library newFunctionWithName:name];
            id<MTLComputePipelineState> pipeline =
                [solver.device newComputePipelineStateWithFunction:fn error:&err];
            if (!pipeline) {
                failure(error, err.localizedDescription);
                return NULL;
            }
            [pipelines addObject:pipeline];
        }
        solver.pipelines = pipelines;
        return (__bridge_retained void *)solver;
    }
}

void bz_release(void *handle) {
    @autoreleasepool { (void)CFBridgingRelease(handle); }
}

void *bz_alloc(void *handle, size_t size, void **contents) {
    @autoreleasepool {
        BZMetalSolver *solver = (__bridge BZMetalSolver *)handle;
        if (size > solver.device.maxBufferLength) return NULL;
        id<MTLBuffer> buffer = [solver.device newBufferWithLength:size
            options:MTLResourceStorageModeShared];
        *contents = buffer.contents;
        return (__bridge_retained void *)buffer;
    }
}

// Keep at most one idle tape. All needed curls are overwritten before use.
// macOS can reclaim its contents while the tape is idle.
static id<MTLBuffer> idleTape;

void *bz_replay(void *handle, size_t size) {
    @autoreleasepool {
        BZMetalSolver *solver = (__bridge BZMetalSolver *)handle;
        id<MTLBuffer> tape = nil;
        @synchronized (BZMetalSolver.class) {
            if (idleTape.device == solver.device && idleTape.length == size) tape = idleTape;
            idleTape = nil;
        }
        if (tape) [tape setPurgeableState:MTLPurgeableStateNonVolatile];
        else if (size <= solver.device.maxBufferLength)
            tape = [solver.device newBufferWithLength:size options:MTLResourceStorageModePrivate];
        return (__bridge_retained void *)tape;
    }
}

void bz_recycle(void *handle) {
    @autoreleasepool {
        id<MTLBuffer> tape = CFBridgingRelease(handle);
        [tape setPurgeableState:MTLPurgeableStateVolatile];
        @synchronized (BZMetalSolver.class) { idleTape = tape; }
    }
}

typedef struct {
    uint32_t pipeline, x, y, z, tx, ty, tz, offset, delta;
} Dispatch;

int bz_run(void *handle, void **buffers, unsigned count, const Dispatch *ops,
           unsigned nops, unsigned depth, unsigned first, unsigned steps, char *error) {
    BZMetalSolver *solver = (__bridge BZMetalSolver *)handle;
    // Bound encoding memory and GPU command duration on long time grids.
    while (steps) {
        @autoreleasepool {
            unsigned chunk = MIN(steps, 64);
            id<MTLCommandBuffer> cmd = [solver.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (!enc) {
                failure(error, @"Could not create Metal command encoder");
                return -1;
            }
            for (unsigned i = 0; i < count; ++i)
                [enc setBuffer:(__bridge id<MTLBuffer>)buffers[i] offset:0 atIndex:i];
            for (unsigned step = first; step < first + chunk; step += depth) {
                for (unsigned i = 0; i < nops; ++i) {
                    const Dispatch op = ops[i];
                    if (step + op.delta >= first + chunk) continue;
                    [enc setComputePipelineState:solver.pipelines[op.pipeline]];
                    // A progress chunk can stop inside a fused time block.
                    uint32_t args[] = {step + op.delta, op.offset,
                                       MIN(depth, first + chunk - step), 0};
                    [enc setBytes:args length:sizeof(args) atIndex:20];
                    [enc dispatchThreads:MTLSizeMake(op.x, op.y, op.z)
                        threadsPerThreadgroup:MTLSizeMake(op.tx, op.ty, op.tz)];
                }
            }
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) {
                failure(error, cmd.error.localizedDescription);
                return -1;
            }
            steps -= chunk;
            first += chunk;
        }
    }
    return 0;
}
