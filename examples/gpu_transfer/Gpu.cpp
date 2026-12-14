// The example's GPU code (compiled as HIP or CUDA): its own buffers, and the kernels that write and check patterns
#include <stdexcept>
#include <string>
#include "Pattern.hpp"

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define gpu(name) hip##name
#define gpuSuccess hipSuccess
#define gpuMemcpyDefault hipMemcpyDefault
#else
#define gpu(name) cuda##name
#define gpuSuccess cudaSuccess
#define gpuMemcpyDefault cudaMemcpyDefault
#endif

namespace
{
void Check(bool ok, const char *call)
{
    if(not ok)
    {
        throw std::runtime_error(std::string(call) + " failed");
    }
}
#define GPU_CALL(call) Check((call) == gpuSuccess, #call)

constexpr int threads = 256;

int Blocks(size_t words)
{
    return static_cast<int>((words + threads - 1) / threads);
}

__global__ void WritePattern(uint64_t *data, size_t words, int sender, int round)
{
    const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if(i < words)
    {
        data[i] = Pattern(sender, round, i);
    }
}

__global__ void CountMismatches(const uint64_t *data, size_t words, int sender, int round,
                                unsigned long long *mismatches)
{
    const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if(i < words and data[i] != Pattern(sender, round, i))
    {
        atomicAdd(mismatches, 1ULL);
    }
}
} // namespace

void *GpuAllocate(size_t bytes)
{
    void *ptr = nullptr;
    GPU_CALL(gpu(Malloc)(&ptr, bytes));
    return ptr;
}

void GpuFree(void *ptr)
{
    GPU_CALL(gpu(Free)(ptr));
}

void GpuCopy(void *dst, const void *src, size_t bytes)
{
    GPU_CALL(gpu(Memcpy)(dst, src, bytes, gpuMemcpyDefault));
}

void GpuFill(void *ptr, unsigned char value, size_t bytes)
{
    GPU_CALL(gpu(Memset)(ptr, value, bytes));
    GPU_CALL(gpu(DeviceSynchronize)());
}

void GpuWritePattern(uint64_t *data, size_t words, int sender, int round)
{
    WritePattern<<<Blocks(words), threads>>>(data, words, sender, round);
    GPU_CALL(gpu(DeviceSynchronize)());
}

long long GpuCountMismatches(const uint64_t *data, size_t words, int sender, int round)
{
    unsigned long long *mismatches = static_cast<unsigned long long *>(GpuAllocate(sizeof(unsigned long long)));
    GPU_CALL(gpu(Memset)(mismatches, 0, sizeof(unsigned long long)));
    CountMismatches<<<Blocks(words), threads>>>(data, words, sender, round, mismatches);
    unsigned long long count = 0;
    GpuCopy(&count, mismatches, sizeof(count));
    GpuFree(mismatches);
    return static_cast<long long>(count);
}

//! \brief Makes the rank's GPU current: its local rank's, among the GPUs it sees (with --gpus-per-task=1, its own)
int GpuSelect(int localRank)
{
    int devices = 0;
    GPU_CALL(gpu(GetDeviceCount)(&devices));
    if(devices == 0)
    {
        throw std::runtime_error("no GPU visible to this rank");
    }
    const int device = localRank % devices;
    GPU_CALL(gpu(SetDevice)(device));
    return device;
}
