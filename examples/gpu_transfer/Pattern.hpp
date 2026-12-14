#ifndef EASYRMA_EXAMPLE_PATTERN_HPP
#define EASYRMA_EXAMPLE_PATTERN_HPP

#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define EXAMPLE_HOST_DEVICE __host__ __device__
#else
#define EXAMPLE_HOST_DEVICE
#endif

//! \brief The word a sender writes at an index in a round: every round and both senders write different bytes
EXAMPLE_HOST_DEVICE inline uint64_t Pattern(int sender, int round, size_t index)
{
    uint64_t z = (static_cast<uint64_t>(sender) << 56) ^ (static_cast<uint64_t>(round) << 40) ^ index;
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

//! \brief GPU memory, for the example's own buffers (the agents allocate theirs)
void *GpuAllocate(size_t bytes);
void GpuFree(void *ptr);
void GpuCopy(void *dst, const void *src, size_t bytes);
void GpuFill(void *ptr, unsigned char value, size_t bytes);

//! \brief Fills words of GPU memory with a sender's pattern of a round, in a GPU kernel
void GpuWritePattern(uint64_t *data, size_t words, int sender, int round);

//! \brief The words of GPU memory that differ from a sender's pattern of a round, counted by a GPU kernel
long long GpuCountMismatches(const uint64_t *data, size_t words, int sender, int round);

#endif // EASYRMA_EXAMPLE_PATTERN_HPP
