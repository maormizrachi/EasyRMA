#ifndef RMA_DEVICE_MEMORY_HPP
#define RMA_DEVICE_MEMORY_HPP

/* The little of a GPU runtime that EasyRMA needs: allocating, freeing, copying and recognizing GPU memory. Built with
   EASYRMA_WITH_GPU, it uses the runtime the build provides: HIP when its header is there, CUDA otherwise
   (EASYRMA_GPU_CUDA picks CUDA when both are). Without EASYRMA_WITH_GPU there is no GPU memory: Available is false, no
   pointer is a device pointer, and allocating one throws. Internal to the library. */

#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>

#if defined(EASYRMA_WITH_GPU)
#if __has_include(<hip/hip_runtime_api.h>) and not defined(EASYRMA_GPU_CUDA)
#define EASYRMA_WITH_HIP
#include <hip/hip_runtime_api.h>
#elif __has_include(<cuda_runtime.h>)
#define EASYRMA_WITH_CUDA
#include <cuda_runtime.h>
#else
#error "EASYRMA_WITH_GPU: neither HIP's nor CUDA's runtime header is on the include path"
#endif
#endif

namespace rma_device
{
enum class Runtime
{
    None,
    Hip,
    Cuda
};

#if defined(EASYRMA_WITH_HIP)
inline constexpr Runtime runtime = Runtime::Hip;
#elif defined(EASYRMA_WITH_CUDA)
inline constexpr Runtime runtime = Runtime::Cuda;
#else
inline constexpr Runtime runtime = Runtime::None;
#endif

inline constexpr bool Available = runtime != Runtime::None;

//! \brief Whether the GPUs are NVIDIA's (CUDA, or HIP on NVIDIA), whose memory the network reaches through CUDA
#if defined(EASYRMA_WITH_CUDA) || defined(__HIP_PLATFORM_NVIDIA__)
inline constexpr bool NvidiaMemory = true;
#else
inline constexpr bool NvidiaMemory = false;
#endif

namespace detail
{
inline void Check(bool ok, const char *call)
{
    if(not ok)
    {
        throw std::runtime_error(std::string("EasyRMA: ") + call + " failed");
    }
}

#if defined(EASYRMA_WITH_HIP)
#define RMA_DEVICE_CALL(call) ::rma_device::detail::Check((call) == hipSuccess, #call)
#elif defined(EASYRMA_WITH_CUDA)
#define RMA_DEVICE_CALL(call) ::rma_device::detail::Check((call) == cudaSuccess, #call)
#endif

[[noreturn]] inline void NoRuntime(void)
{
    throw std::runtime_error("EasyRMA: GPU memory requested, but the library was built without a GPU runtime "
                             "(define EASYRMA_WITH_HIP or EASYRMA_WITH_CUDA)");
}

//! \brief Runs call with device as the current GPU (-1: the current one stays)
template<typename Call>
void OnDevice(int device, const Call &call)
{
#if defined(EASYRMA_WITH_HIP)
    int previous = 0;
    RMA_DEVICE_CALL(hipGetDevice(&previous));
    if(device >= 0 and device != previous) RMA_DEVICE_CALL(hipSetDevice(device));
    call();
    if(device >= 0 and device != previous) RMA_DEVICE_CALL(hipSetDevice(previous));
#elif defined(EASYRMA_WITH_CUDA)
    int previous = 0;
    RMA_DEVICE_CALL(cudaGetDevice(&previous));
    if(device >= 0 and device != previous) RMA_DEVICE_CALL(cudaSetDevice(device));
    call();
    if(device >= 0 and device != previous) RMA_DEVICE_CALL(cudaSetDevice(previous));
#else
    (void)device;
    (void)call;
    NoRuntime();
#endif
}
} // namespace detail

/*! \brief bytes of zeroed memory on GPU device (-1: the current GPU). The zeroing is finished on return: a memset is
    asynchronous, and one still queued when peers already write into the memory would erase their data. On AMD GPUs
    the memory is uncached: the NIC writes it behind the GPU's L2, which hipMalloc's memory keeps across kernels, so
    kernels would read stale lines of reused memory (NVIDIA's L2 sits in front of the memory, so it stays coherent). */
inline void *Allocate(std::size_t bytes, int device)
{
    (void)bytes; // unused without a GPU runtime
    void *ptr = nullptr;
    detail::OnDevice(device, [&]()
    {
#if defined(EASYRMA_WITH_HIP)
        RMA_DEVICE_CALL(hipExtMallocWithFlags(&ptr, bytes, hipDeviceMallocUncached));
        RMA_DEVICE_CALL(hipMemset(ptr, 0, bytes));
        RMA_DEVICE_CALL(hipDeviceSynchronize());
#elif defined(EASYRMA_WITH_CUDA)
        RMA_DEVICE_CALL(cudaMalloc(&ptr, bytes));
        RMA_DEVICE_CALL(cudaMemset(ptr, 0, bytes));
        RMA_DEVICE_CALL(cudaDeviceSynchronize());
#endif
    });
    return ptr;
}

//! \brief bytes of zeroed, pinned host memory that GPU kernels can also address (with the same pointer)
inline void *AllocateMapped(std::size_t bytes)
{
    void *ptr = nullptr;
#if defined(EASYRMA_WITH_HIP)
    RMA_DEVICE_CALL(hipHostMalloc(&ptr, bytes, hipHostMallocMapped));
#elif defined(EASYRMA_WITH_CUDA)
    RMA_DEVICE_CALL(cudaHostAlloc(&ptr, bytes, cudaHostAllocMapped));
#else
    (void)bytes;
    detail::NoRuntime();
#endif
    std::memset(ptr, 0, bytes);
    return ptr;
}

//! \brief Frees what Allocate (mapped false) or AllocateMapped (mapped true) gave
inline void Free(void *ptr, bool mapped)
{
    if(not ptr)
    {
        return;
    }
#if defined(EASYRMA_WITH_HIP)
    RMA_DEVICE_CALL(mapped ? hipHostFree(ptr) : hipFree(ptr));
#elif defined(EASYRMA_WITH_CUDA)
    RMA_DEVICE_CALL(mapped ? cudaFreeHost(ptr) : cudaFree(ptr));
#else
    (void)mapped;
    detail::NoRuntime();
#endif
}

//! \brief Whether ptr is in a GPU's memory (host memory, pinned or not, is not); device: that GPU
inline bool IsDevicePointer(const void *ptr, int *device = nullptr)
{
#if defined(EASYRMA_WITH_HIP)
    hipPointerAttribute_t attributes{};
    if(hipPointerGetAttributes(&attributes, ptr) != hipSuccess)
    {
        (void)hipGetLastError(); // memory HIP never saw: host memory
        return false;
    }
#if HIP_VERSION_MAJOR >= 6
    const bool onDevice = attributes.type == hipMemoryTypeDevice;
#else
    const bool onDevice = attributes.memoryType == hipMemoryTypeDevice;
#endif
    if(onDevice and device) *device = attributes.device;
    return onDevice;
#elif defined(EASYRMA_WITH_CUDA)
    cudaPointerAttributes attributes{};
    if(cudaPointerGetAttributes(&attributes, ptr) != cudaSuccess)
    {
        (void)cudaGetLastError();
        return false;
    }
    const bool onDevice = attributes.type == cudaMemoryTypeDevice;
    if(onDevice and device) *device = attributes.device;
    return onDevice;
#else
    (void)ptr;
    (void)device;
    return false;
#endif
}

//! \brief Copies bytes between any two places, host or GPU; returns when the copy is done
inline void Copy(void *dst, const void *src, std::size_t bytes)
{
    if(bytes == 0)
    {
        return;
    }
#if defined(EASYRMA_WITH_HIP)
    RMA_DEVICE_CALL(hipMemcpy(dst, src, bytes, hipMemcpyDefault));
#elif defined(EASYRMA_WITH_CUDA)
    RMA_DEVICE_CALL(cudaMemcpy(dst, src, bytes, cudaMemcpyDefault));
#else
    std::memcpy(dst, src, bytes);
#endif
}
} // namespace rma_device

#endif // RMA_DEVICE_MEMORY_HPP
