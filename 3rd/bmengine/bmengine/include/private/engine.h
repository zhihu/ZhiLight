#pragma once
#include "bmengine/core/dtype.h"
#include "bmengine/core/engine_config.h"
#include "bmengine/core/thread_pool.h"
#include "bmengine/c10d/host_communicator.hpp"
#include <mutex>
#include <stack>
#include <nccl.h>
#include <cublasLt.h>
#include <cuda_runtime.h>

#include "private/allocator.h"
#include "private/stream.h"


namespace bmengine {
namespace core {

class DeviceHandles {
public:
    int dev_id;
    cudaStream_t stream;
    cublasHandle_t cublas_handle;
#if defined(USE_HIP)
    // A hipBLAS handle wraps a rocBLAS handle, not a hipBLASLt one, so unlike
    // cuBLAS it cannot be cast to the Lt handle type.
    cublasLtHandle_t cublaslt_handle;
#endif
    ncclComm_t comm;

    // the following four parameters determine the weights range of the model
    int tp_rank;
    int tp_size;
    int pp_rank;
    int pp_size;

    int compute_capability;
    int mp_count;
    int l2_cache_size;
    int max_shared_memory;

    DeviceHandles(
        int dev_id,
        ncclUniqueId uniqueID,
        int tp_rank = 0,
        int tp_size = 1,
        int pp_rank = 0,
        int pp_size = 1);
    ~DeviceHandles();
    DeviceHandles(const DeviceHandles&) = delete;
    DeviceHandles& operator=(const DeviceHandles&) = delete;
    DeviceHandles(DeviceHandles&&) = default;
    DeviceHandles& operator=(DeviceHandles&&) = delete;
};

class Tensor;
class Context;
class EngineImpl {
    friend class Engine;
    std::vector<DeviceHandles*> handles;
    std::vector<MemoryAllocator*> allocators;
    std::vector<StreamAllocator*> streams;
    std::vector<std::mutex*> device_lock;
    std::vector<TaskThreadPool*> device_threads;
    // for host
    c10d::HostCommunicator* host_comm;
    // for nccl
    std::vector<ncclUniqueId> uniqueIDs;
    int world_size_;
    int local_ranks_;

    int debug;
    bool is_mem_frozen { false };

public:
    EngineImpl(const std::vector<DeviceConfiguration>& cfg, const DistConfiguration& dist_cfg);
    ~EngineImpl();
    EngineImpl(const EngineImpl&) = delete;
    EngineImpl& operator=(const EngineImpl&) = delete;
    EngineImpl(EngineImpl&&) = delete;
    EngineImpl& operator=(EngineImpl&&) = delete;

    Context create_context(const std::vector<int>& devices) const;

    /* Thread-safe API */
    DeviceHandles* get_device_handle(int dev_id);
    void alloc_device(int dev_id);
    void release_device(int dev_id);
    cudaStream_t create_stream(int dev_id);
    void destroy_stream(int dev_id, cudaStream_t stream);

    MemoryAllocator* get_allocator(int dev_id) {
        return allocators[dev_id];
    }
    Memory alloc_memory(int dev_id, size_t size, size_t round_up_bytes = 512);
    Tensor alloc_tensor(int dev_id, const std::vector<size_t>& shape, DataType dtype);
    void get_parameter(const std::string& name, Tensor* tensor);
    void init_parameter(const std::string& name, Tensor* tensor);

    GPUInfo get_gpu_info(int dev_id);
    int num_gpus() const;
    int world_size() const { return world_size_; }
    int nnodes() const;
    int node_rank() const;

    void print_memory_summary();
    void freeze_model_memory();

    void device_foreach(std::function<void(int)>& fn);
    std::mutex log_mutex;
};

} // namespace core

} // namespace bmengine
