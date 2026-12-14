#ifndef RMA_MEMORY_SPACE_HPP
#define RMA_MEMORY_SPACE_HPP

/*! \brief Where an agent's buffer lives: in host memory, or in a GPU's.

  GPU memory needs the library built with EASYRMA_WITH_GPU (and the GPU runtime, HIP or CUDA, on the include path).
  RMA works between any two of them, on one machine or on two: an agent whose buffer is on a GPU is written from host
  memory or from another GPU, and read into either, with the same calls. The origin of a Put (or the result of a Get)
  may itself be host or GPU memory; the library finds out which.

    auto queue = RMAFactory::Create<Packet>(RDMA_Type::AUTO_RDMA, n, comm, MemorySpace::Device());
    queue->Put(packetsOnMyGpu, count, peer, offset);   // straight into the peer's GPU
*/
struct MemorySpace
{
    enum class Kind
    {
        Host,
        Device
    };

    Kind kind = Kind::Host;
    int device = -1; //!< the GPU of a Device space; -1 is the calling thread's current GPU

    static MemorySpace Host()
    {
        return MemorySpace{};
    }

    static MemorySpace Device(int device = -1)
    {
        return MemorySpace{Kind::Device, device};
    }

    bool IsHost() const
    {
        return this->kind == Kind::Host;
    }

    bool IsDevice() const
    {
        return this->kind == Kind::Device;
    }
};

#endif // RMA_MEMORY_SPACE_HPP
