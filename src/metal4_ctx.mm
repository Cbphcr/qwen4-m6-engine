#import "metal4_ctx.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <unordered_map>

namespace q4 {

static constexpr size_t kArenaChunkBytes = 256ULL * 1024 * 1024; // 256 MB chunks with best-fit packing!
static constexpr size_t kConstRingBytes  = 4ULL * 1024 * 1024;   // 4 MB per-frame constant arena

struct ArenaChunk {
    id<MTLBuffer> buf = nil;
    uint8_t *cpu_base = nullptr;
    uint64_t gpu_base = 0;
    size_t capacity = 0;
    size_t used = 0;
};

struct Metal4Context::Impl {
    id<MTLDevice> dev = nil;
    id<MTLLibrary> lib = nil;
    id<MTL4CommandQueue> q4 = nil;
    id<MTL4CommandAllocator> alloc4 = nil;
    id<MTL4CommandBuffer> cb4 = nil;
    id<MTL4ComputeCommandEncoder> enc4 = nil;
    id<MTL4ArgumentTable> args4 = nil;
    id<MTLResidencySet> resSet = nil;
    id<MTLSharedEvent> event = nil;
    uint64_t eventVal = 0;

    std::unordered_map<std::string, id<MTLComputePipelineState>> psos;
    std::vector<id<MTLBuffer>> allBufs;
    std::vector<ArenaChunk> arenas;

    M4Buffer constRing{};
    size_t constOff = 0;
    size_t totalBytes = 0;
};

Metal4Context::~Metal4Context() {
    shutdown();
}

bool Metal4Context::init(const std::string &shader_path) {
    return init(std::vector<std::string>{shader_path});
}

bool Metal4Context::init(const std::vector<std::string> &shader_paths) {
    @autoreleasepool {
        d_ = new Impl();
        d_->dev = MTLCreateSystemDefaultDevice();
        if (!d_->dev) {
            std::fprintf(stderr, "[metal4] MTLCreateSystemDefaultDevice() returned nil\n");
            return false;
        }

        NSError *err = nil;
        NSMutableString *combined = [NSMutableString string];
        for (const auto &sp : shader_paths) {
            NSString *src = [NSString stringWithContentsOfFile:@(sp.c_str())
                                                      encoding:NSUTF8StringEncoding
                                                         error:&err];
            if (!src) {
                std::fprintf(stderr, "[metal4] Failed to read shader %s: %s\n",
                             sp.c_str(), err ? [[err localizedDescription] UTF8String] : "unknown");
                return false;
            }
            [combined appendString:src];
            [combined appendString:@"\n"];
        }

        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_0;
        d_->lib = [d_->dev newLibraryWithSource:combined options:opts error:&err];
        if (!d_->lib) {
            std::fprintf(stderr, "[metal4] MSL 4.0 compile FAILED:\n%s\n",
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }

        if (@available(macOS 26.0, *)) {
            d_->q4 = [d_->dev newMTL4CommandQueue];
            d_->alloc4 = [d_->dev newCommandAllocator];
            d_->cb4 = [d_->dev newCommandBuffer];

            MTL4ArgumentTableDescriptor *atd = [MTL4ArgumentTableDescriptor new];
            atd.maxBufferBindCount = 24;
            atd.maxTextureBindCount = 0;
            atd.maxSamplerStateBindCount = 0;
            d_->args4 = [d_->dev newArgumentTableWithDescriptor:atd error:&err];

            MTLResidencySetDescriptor *rsd = [MTLResidencySetDescriptor new];
            rsd.initialCapacity = 512;
            d_->resSet = [d_->dev newResidencySetWithDescriptor:rsd error:&err];

            d_->event = [d_->dev newSharedEvent];
            if (d_->q4 && d_->alloc4 && d_->cb4 && d_->args4 && d_->resSet && d_->event) {
                [d_->q4 addResidencySet:d_->resSet];
                has_mtl4_ = true;
            }
        }
        if (!has_mtl4_) {
            std::fprintf(stderr, "[metal4] Metal 4 API unavailable on this OS/device\n");
            return false;
        }

        d_->constRing = alloc_buffer(kConstRingBytes);
        return true;
    }
}

void Metal4Context::shutdown() {
    if (!d_) return;
    @autoreleasepool {
        d_->psos.clear();
        d_->arenas.clear();
        d_->allBufs.clear();
        delete d_;
        d_ = nullptr;
    }
}

std::string Metal4Context::device_name() const {
    if (!d_ || !d_->dev) return "none";
    return [[d_->dev name] UTF8String];
}

size_t Metal4Context::total_allocated_bytes() const {
    return d_ ? d_->totalBytes : 0;
}

M4Buffer Metal4Context::alloc_static(size_t bytes) {
    M4Buffer out{};
    if (bytes == 0) bytes = 64;
    const size_t aligned = (bytes + 255) & ~size_t(255);

    // Oversized allocation gets its own dedicated MTLBuffer
    if (aligned > kArenaChunkBytes) {
        return alloc_buffer(aligned);
    }

    // Best-fit search across ALL existing arena chunks (eliminates hundreds of MB of dead holes!)
    ArenaChunk *best = nullptr;
    size_t best_rem = SIZE_MAX;
    for (auto &c : d_->arenas) {
        if (c.used + aligned <= c.capacity) {
            size_t rem = c.capacity - (c.used + aligned);
            if (rem < best_rem) {
                best_rem = rem;
                best = &c;
            }
        }
    }
    if (best) {
        out.impl = (__bridge void *)best->buf;
        out.cpu_ptr = best->cpu_base + best->used;
        out.gpu_addr = best->gpu_base + best->used;
        out.length = aligned;
        best->used += aligned;
        return out;
    }

    // Allocate a new 256 MB arena chunk
    @autoreleasepool {
        id<MTLBuffer> b = [d_->dev newBufferWithLength:kArenaChunkBytes options:MTLResourceStorageModeShared];
        if (!b) {
            std::fprintf(stderr, "[metal4] alloc_static new chunk (%zu MB) failed\n", kArenaChunkBytes >> 20);
            return out;
        }
        d_->allBufs.push_back(b);
        [d_->resSet addAllocation:b];
        d_->totalBytes += kArenaChunkBytes;

        ArenaChunk c;
        c.buf = b;
        c.cpu_base = static_cast<uint8_t *>(b.contents);
        c.gpu_base = b.gpuAddress;
        c.capacity = kArenaChunkBytes;
        c.used = aligned;
        d_->arenas.push_back(c);

        out.impl = (__bridge void *)b;
        out.cpu_ptr = c.cpu_base;
        out.gpu_addr = c.gpu_base;
        out.length = aligned;
    }
    return out;
}

M4Buffer Metal4Context::alloc_static_with_data(const void *data, size_t bytes) {
    M4Buffer b = alloc_static(bytes);
    if (b.cpu_ptr && data && bytes > 0) {
        std::memcpy(b.cpu_ptr, data, bytes);
    }
    return b;
}

M4Buffer Metal4Context::alloc_buffer(size_t bytes) {
    M4Buffer out{};
    if (bytes == 0) bytes = 64;
    size_t aligned = (bytes + 255) & ~size_t(255);
    @autoreleasepool {
        id<MTLBuffer> b = [d_->dev newBufferWithLength:aligned options:MTLResourceStorageModeShared];
        if (!b) {
            std::fprintf(stderr, "[metal4] alloc_buffer(%zu) failed\n", aligned);
            return out;
        }
        d_->allBufs.push_back(b);
        [d_->resSet addAllocation:b];
        d_->totalBytes += aligned;
        out.impl = (__bridge void *)b;
        out.cpu_ptr = b.contents;
        out.gpu_addr = b.gpuAddress;
        out.length = aligned;
    }
    return out;
}

M4Buffer Metal4Context::alloc_buffer_with_data(const void *data, size_t bytes) {
    M4Buffer b = alloc_buffer(bytes);
    if (b.cpu_ptr && data && bytes > 0) {
        std::memcpy(b.cpu_ptr, data, bytes);
    }
    return b;
}

void Metal4Context::free_buffer(M4Buffer &buf) {
    buf = {};
}

void Metal4Context::commit_residency() {
    @autoreleasepool {
        if (d_ && d_->resSet) {
            [d_->resSet commit];
        }
    }
}

M4Pipeline Metal4Context::get_pipeline(const std::string &fn_name) {
    M4Pipeline out{};
    @autoreleasepool {
        auto it = d_->psos.find(fn_name);
        if (it != d_->psos.end()) {
            out.impl = (__bridge void *)it->second;
            return out;
        }
        NSError *err = nil;
        id<MTLFunction> fn = [d_->lib newFunctionWithName:@(fn_name.c_str())];
        if (!fn) {
            std::fprintf(stderr, "[metal4] function '%s' not found\n", fn_name.c_str());
            return out;
        }
        id<MTLComputePipelineState> pso = [d_->dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            std::fprintf(stderr, "[metal4] pipeline '%s' failed: %s\n",
                         fn_name.c_str(), err ? [[err localizedDescription] UTF8String] : "unknown");
            return out;
        }
        d_->psos[fn_name] = pso;
        out.impl = (__bridge void *)pso;
    }
    return out;
}

void Metal4Context::begin_frame() {
    d_->constOff = 0;
    if (@available(macOS 26.0, *)) {
        [d_->alloc4 reset];
        [d_->cb4 beginCommandBufferWithAllocator:d_->alloc4];
        [d_->cb4 useResidencySet:d_->resSet];
        d_->enc4 = [d_->cb4 computeCommandEncoder];
        [d_->enc4 setArgumentTable:d_->args4];
    }
}

void Metal4Context::set_pipeline(const M4Pipeline &pso) {
    if (@available(macOS 26.0, *)) {
        [d_->enc4 setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso.impl];
    }
}

void Metal4Context::set_arg_addr(uint32_t idx, uint64_t gpu_addr) {
    if (@available(macOS 26.0, *)) {
        [d_->args4 setAddress:gpu_addr atIndex:idx];
    }
}

uint64_t Metal4Context::push_const(const void *data, size_t bytes) {
    const size_t aligned = (bytes + 63) & ~size_t(63);
    if (d_->constOff + aligned > kConstRingBytes) {
        std::fprintf(stderr, "[metal4] constRing overflow!\n");
        return d_->constRing.gpu_addr;
    }
    uint8_t *dst = static_cast<uint8_t *>(d_->constRing.cpu_ptr) + d_->constOff;
    std::memcpy(dst, data, bytes);
    const uint64_t addr = d_->constRing.gpu_addr + d_->constOff;
    d_->constOff += aligned;
    return addr;
}

void Metal4Context::set_arg_const(uint32_t idx, const void *data, size_t bytes) {
    set_arg_addr(idx, push_const(data, bytes));
}

void Metal4Context::set_tg_mem(uint32_t idx, size_t bytes) {
    if (@available(macOS 26.0, *)) {
        [d_->enc4 setThreadgroupMemoryLength:bytes atIndex:idx];
    }
}

void Metal4Context::dispatch_tg(uint32_t gx, uint32_t gy, uint32_t gz,
                                uint32_t tx, uint32_t ty, uint32_t tz) {
    if (@available(macOS 26.0, *)) {
        [d_->enc4 dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
                 threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
    }
}

void Metal4Context::dispatch_tg_indirect(uint64_t indirect_gpu_addr,
                                         uint32_t tx, uint32_t ty, uint32_t tz) {
    if (@available(macOS 26.0, *)) {
        [d_->enc4 dispatchThreadgroupsWithIndirectBuffer:indirect_gpu_addr
                                   threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
    }
}

void Metal4Context::barrier_dispatch() {
    if (@available(macOS 26.0, *)) {
        [d_->enc4 barrierAfterEncoderStages:MTLStageDispatch
                        beforeEncoderStages:MTLStageDispatch
                          visibilityOptions:(MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias)];
    }
}

double Metal4Context::end_and_wait_ms() {
    double gpu_ms = 0.0;
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            [d_->enc4 endEncoding];
            d_->enc4 = nil;
            [d_->cb4 endCommandBuffer];

            __block double fb_ms = -1.0;
            MTL4CommitOptions *copts = [MTL4CommitOptions new];
            [copts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                if (fb.error) {
                    std::fprintf(stderr, "[metal4] Commit feedback ERROR: %s\n",
                                 [[fb.error localizedDescription] UTF8String]);
                }
                fb_ms = (fb.GPUEndTime - fb.GPUStartTime) * 1000.0;
            }];

            const uint64_t target = ++d_->eventVal;
            auto t0 = std::chrono::steady_clock::now();
            id<MTL4CommandBuffer> cbs[1] = { d_->cb4 };
            [d_->q4 commit:cbs count:1 options:copts];
            [d_->q4 signalEvent:d_->event value:target];
            if (![d_->event waitUntilSignaledValue:target timeoutMS:30000]) {
                std::fprintf(stderr, "[metal4] GPU wait TIMEOUT (target=%llu, signaled=%llu)\n",
                             (unsigned long long)target, (unsigned long long)d_->event.signaledValue);
            }
            auto t1 = std::chrono::steady_clock::now();

            gpu_ms = (fb_ms > 0.0) ? fb_ms : std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
    }
    return gpu_ms;
}

} // namespace q4
