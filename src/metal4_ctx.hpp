#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace q4 {

struct M4Buffer {
    void *impl = nullptr;     // retained id<MTLBuffer> (bridged)
    void *cpu_ptr = nullptr;
    uint64_t gpu_addr = 0;
    size_t length = 0;
};

struct M4Pipeline {
    void *impl = nullptr;     // retained id<MTLComputePipelineState>
};

// Native Apple Metal 4 (MTL4CommandQueue + MTL4CommandAllocator + MTL4CommandBuffer
// + MTL4ArgumentTable + MTLResidencySet + MTLSharedEvent) compute runtime.
class Metal4Context {
public:
    Metal4Context() = default;
    ~Metal4Context();

    bool init(const std::string &shader_path);
    bool init(const std::vector<std::string> &shader_paths);
    void shutdown();

    std::string device_name() const;
    bool supports_metal4() const { return has_mtl4_; }

    // Arena-backed sub-allocation for static weights (keeps MTLResidencySet tiny: ~30 chunks for 15.5 GB!)
    M4Buffer alloc_static(size_t bytes);
    M4Buffer alloc_static_with_data(const void *data, size_t bytes);

    // Standalone buffer allocation (e.g., mutable scratch / KV / indirect buffers)
    M4Buffer alloc_buffer(size_t bytes);
    M4Buffer alloc_buffer_with_data(const void *data, size_t bytes);
    void free_buffer(M4Buffer &buf);
    void commit_residency(); // makes all allocated buffers resident in one ResidencySet

    M4Pipeline get_pipeline(const std::string &fn_name);

    // Command recording (native Metal 4 single-encoder + explicit dispatch barriers)
    void begin_frame();
    void set_pipeline(const M4Pipeline &pso);
    void set_arg_addr(uint32_t idx, uint64_t gpu_addr);
    // Bump-allocates from per-frame 2MB constant ring buffer and binds at idx (zero malloc!)
    uint64_t push_const(const void *data, size_t bytes);
    void set_arg_const(uint32_t idx, const void *data, size_t bytes);
    void set_tg_mem(uint32_t idx, size_t bytes);
    void dispatch_tg(uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx, uint32_t ty, uint32_t tz);
    void dispatch_tg_indirect(uint64_t indirect_gpu_addr, uint32_t tx, uint32_t ty, uint32_t tz);
    void barrier_dispatch();
    double end_and_wait_ms(); // commits Metal 4 CB, waits on MTLSharedEvent, returns GPU ms

    size_t total_allocated_bytes() const;

private:
    struct Impl;
    Impl *d_ = nullptr;
    bool has_mtl4_ = false;
};

} // namespace q4
