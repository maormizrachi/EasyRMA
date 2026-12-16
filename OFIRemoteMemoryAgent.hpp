#ifndef OFI_REMOTE_MEMORY_AGENT_HPP
#define OFI_REMOTE_MEMORY_AGENT_HPP

#include <cassert>

#ifdef __WITH_OFI

#include "RemoteMemoryAgent.hpp"
#include "OFIContext.hpp"
#include "DeviceMemory.hpp"
#include "RMAMembers.hpp"
#include <rdma/fabric.h>
#include <mpi.h>
#include <cstring>
#include <cstdlib>
#include <algorithm>
#include <vector>
#include <unordered_map>
#include <stdexcept>
#include <memory>
#include <string>
#include <type_traits>

/* GPU memory: a Device agent's buffer is in GPU memory when the provider reaches GPU memory (FI_HMEM), and otherwise
   in pinned host memory that GPU kernels address with the same pointer, so that the agent works the same either way.
   The source of a Put (and the result of a Get) may be GPU memory too: it is read (written) in place when the provider
   reaches it, and goes through host staging otherwise. Atomics need a buffer in host memory. */
template<typename T>
class OFIRemoteMemoryAgent : public RemoteMemoryAgent<T>
{
public:
    OFIRemoteMemoryAgent(size_t count, OFIContext &context, MPI_Comm agent_comm,
                         MemorySpace space = MemorySpace::Host())
        : OFIRemoteMemoryAgent(count, context, RMAMembers(agent_comm), space)
    {
    }

    //! \brief An agent shared by members (collective over them)
    OFIRemoteMemoryAgent(size_t count, OFIContext &context, const RMAMembers &members,
                         MemorySpace space = MemorySpace::Host())
        : count(count), context(context), members(members), space(space),
          buffer_on_device(space.IsDevice() and context.SupportsDeviceMemory()),
          buffer_mapped(space.IsDevice() and not context.SupportsDeviceMemory()),
          owned_buffer(), buffer(nullptr), mr(nullptr),
          scratch(nullptr), scratch_mr(nullptr),
          staging_storage(), staging(nullptr), staging_mr(nullptr), staging_size(0),
          staging_next(0), staging_active_target(-1),
          next_ext_key(1), freed(false), owns_memory(true)
    {
        this->AllocateAndRegister(count);
        this->ExchangeMemberInfo();
    }

    //! \brief An agent over the caller's buffer, in host or GPU memory (found from the pointer)
    OFIRemoteMemoryAgent(T *user_buffer, size_t count, OFIContext &context, MPI_Comm agent_comm)
        : OFIRemoteMemoryAgent(user_buffer, count, context, RMAMembers(agent_comm))
    {
    }

    //! \brief An agent over the caller's buffer, shared by members (collective over them)
    OFIRemoteMemoryAgent(T *user_buffer, size_t count, OFIContext &context, const RMAMembers &members)
        : count(count), context(context), members(members), space(MemorySpace::Host()),
          buffer_on_device(false), buffer_mapped(false),
          owned_buffer(), buffer(user_buffer), mr(nullptr),
          scratch(nullptr), scratch_mr(nullptr),
          staging_storage(), staging(nullptr), staging_mr(nullptr), staging_size(0),
          staging_next(0), staging_active_target(-1),
          next_ext_key(1), freed(false), owns_memory(false)
    {
        int device = -1;
        if(rma_device::IsDevicePointer(user_buffer, &device))
        {
            if(not this->context.SupportsDeviceMemory())
            {
                throw std::runtime_error("OFIRemoteMemoryAgent: the provider cannot reach GPU memory, so it cannot use "
                                         "a caller's GPU buffer; create the agent with MemorySpace::Device() instead");
            }
            this->space = MemorySpace::Device(device);
            this->buffer_on_device = true;
        }
        this->RegisterUserBuffer(count);
        this->ExchangeMemberInfo();
    }

    ~OFIRemoteMemoryAgent() override
    {
        if(not std::uncaught_exceptions() and not this->freed)
        {
            this->Free();
        }
    }

    T *GetLocalPointer() override
    {
        return this->buffer;
    }

    MemorySpace GetMemorySpace() const override
    {
        return this->space;
    }

    size_t GetCount() const override
    {
        return this->count;
    }

    void Put(const T *origin, size_t count, int target_rank,
             size_t target_disp, bool flush = true, uint32_t source_lkey = 0) override
    {
        if(target_rank == this->my_agent_rank)
        {
            this->CopyElements(this->buffer + target_disp, origin, count);
            return;
        }

        int world_target = this->rank_map[target_rank];
        const OFIRemoteRegion &remote = this->remote_regions[target_rank];
        uint64_t remote_addr = remote.addr + target_disp * sizeof(T);

        const Source source = this->PrepareSource(origin, count, world_target, source_lkey);
        this->context.PostRDMAWrite(world_target, source.data, count * sizeof(T),
                                    source.desc, remote_addr, remote.key, flush or source.temp_mr);
        this->FinishSource(source, target_rank, flush);
    }

    void PutScatter(const T *contiguous_source, const uint32_t *target_disps,
                    size_t count, int target_rank, bool flush = true) override
    {
        if(count == 0) return;

        if(target_rank == this->my_agent_rank)
        {
            for(size_t i = 0; i < count; i++)
            {
                this->CopyElements(this->buffer + target_disps[i], contiguous_source + i, 1);
            }
            return;
        }

        int world_target = this->rank_map[target_rank];
        const OFIRemoteRegion &remote = this->remote_regions[target_rank];

        const Source source = this->PrepareSource(contiguous_source, count, world_target, 0);
        for(size_t i = 0; i < count; i++)
        {
            uint64_t remote_addr = remote.addr + target_disps[i] * sizeof(T);
            this->context.PostRDMAWrite(world_target, source.data + i, sizeof(T),
                                        source.desc, remote_addr, remote.key, false);
        }
        this->FinishSource(source, target_rank, flush);
    }

    void PutBatch(const T *source, size_t total_elements,
                  const typename RemoteMemoryAgent<T>::PutBatchEntry *entries, size_t num_entries,
                  int target_rank, bool flush = true, uint32_t source_lkey = 0) override
    {
        if(num_entries == 0) return;

        if(target_rank == this->my_agent_rank)
        {
            for(size_t i = 0; i < num_entries; i++)
            {
                this->CopyElements(this->buffer + entries[i].target_disp,
                                   source + entries[i].source_offset, entries[i].count);
            }
            return;
        }

        int world_target = this->rank_map[target_rank];
        const OFIRemoteRegion &remote = this->remote_regions[target_rank];

        const Source prepared = this->PrepareSource(source, total_elements, world_target, source_lkey);
        for(size_t i = 0; i < num_entries; i++)
        {
            uint64_t remote_addr = remote.addr + entries[i].target_disp * sizeof(T);
            this->context.PostRDMAWrite(world_target, prepared.data + entries[i].source_offset,
                entries[i].count * sizeof(T), prepared.desc, remote_addr, remote.key, false);
        }
        this->FinishSource(prepared, target_rank, flush);
    }

    typename RemoteMemoryAgent<T>::SourceRegistration RegisterExternalSource(const void *data, size_t bytes) override
    {
        if(bytes == 0) return {};
        const bool on_device = rma_device::IsDevicePointer(data);
        if(on_device and not this->context.SupportsDeviceMemory())
        {
            return {}; // the provider cannot read it there: Put stages it through host memory
        }
        // Native RDM providers such as CXI have a constrained provider-key
        // space. RankHandler may keep one source registration per peer, which
        // can exhaust that space at Frontier scale. RDM writes already support
        // bounded temporary registration or the shared staging MR, so reserve
        // persistent source registrations for connected verbs/MSG endpoints.
        // GPU memory is read in place only through a registration, so it is kept on every provider.
        if(not on_device and not this->context.IsConnectedMode()) return {};
        fid_mr *ext_mr = this->Register(data, bytes, on_device);
        uint32_t key = this->next_ext_key++;
        this->external_registrations[key] = {ext_mr, fi_mr_desc(ext_mr)};
        return {key, reinterpret_cast<uint64_t>(ext_mr)};
    }

    void DeregisterExternalSource(uint64_t handle) override
    {
        if(not handle) return;
        fid_mr *ext_mr = reinterpret_cast<fid_mr*>(handle);
        for(auto it = this->external_registrations.begin(); it != this->external_registrations.end(); ++it)
        {
            if(it->second.mr == ext_mr)
            {
                this->external_registrations.erase(it);
                break;
            }
        }
        this->context.DeregisterMemory(ext_mr);
    }

    void Get(T *result, size_t count, int target_rank, size_t target_disp, bool flush = true) const override
    {
        if(target_rank == this->my_agent_rank)
        {
            this->CopyElements(result, this->buffer + target_disp, count);
            return;
        }

        int world_target = this->rank_map[target_rank];
        const OFIRemoteRegion &remote = this->remote_regions[target_rank];
        uint64_t remote_addr = remote.addr + target_disp * sizeof(T);

        bool external = not this->IsInBuffer(result, count);
        void *local_addr = result;
        void *local_desc = this->BufferDesc();

        if(external)
        {
            local_addr = this->AllocateStaging(count, world_target);
            local_desc = this->StagingDesc();
        }

        this->context.PostRDMARead(world_target, local_addr, count * sizeof(T),
                                   local_desc, remote_addr, remote.key, true);

        if(flush)
        {
            this->context.DrainCompletions();
            if(external)
            {
                this->CopyElements(result, static_cast<T*>(local_addr), count); // into GPU memory too
            }
            this->ResetStaging();
        }
    }

    void CompareAndSwap(const T &desired, const T &expected, T &old_value,
                        int target_rank, size_t target_disp, bool flush = true) override
    {
        if constexpr(sizeof(T) <= 8)
        {
            this->RequireHostBuffer("CompareAndSwap");
            if(target_rank == this->my_agent_rank)
            {
                this->CompareAndSwapLocal(desired, expected, old_value, target_disp);
                return;
            }

            int world_target = this->rank_map[target_rank];
            const OFIRemoteRegion &remote = this->remote_regions[target_rank];
            uint64_t remote_addr = remote.addr + target_disp * sizeof(T);
            const unsigned shift = this->AtomicWordShift(remote_addr);
            remote_addr = this->AtomicWordAddress(remote_addr);

            // scratch layout: [0]=result, [1]=swap, [2]=compare
            // All operands must reside in registered memory for fi_compare_atomic.
            this->scratch[1] = 0;
            this->scratch[2] = 0;
            this->scratch[1] = this->AtomicBits(desired) << shift;
            this->scratch[2] = this->AtomicBits(expected) << shift;

            this->context.PostAtomicCAS(world_target,
                &this->scratch[1], this->ScratchDesc(),
                &this->scratch[2], this->ScratchDesc(),
                &this->scratch[0], this->ScratchDesc(),
                remote_addr, remote.key, FI_UINT64, true);

            if(flush)
            {
                this->context.DrainCompletions();
            }

            this->StoreAtomicBits(old_value, this->scratch[0] >> shift);
        }
        else
        {
            (void)desired; (void)expected; (void)old_value;
            (void)target_rank; (void)target_disp; (void)flush;
            throw std::runtime_error("CompareAndSwap requires sizeof(T) <= 8");
        }
    }

    T FetchAndAdd(const T &addend, int target_rank, size_t target_disp, bool flush = true) override
    {
        if constexpr(sizeof(T) <= 8)
        {
            this->RequireHostBuffer("FetchAndAdd");
            if(target_rank == this->my_agent_rank)
            {
                return this->FetchAndAddLocal(addend, target_disp);
            }

            int world_target = this->rank_map[target_rank];
            const OFIRemoteRegion &remote = this->remote_regions[target_rank];
            uint64_t remote_addr = remote.addr + target_disp * sizeof(T);
            const unsigned shift = this->AtomicWordShift(remote_addr);
            remote_addr = this->AtomicWordAddress(remote_addr);

            // scratch layout: [0]=result, [1]=addend
            // All operands must reside in registered memory for fi_fetch_atomic.
            this->scratch[1] = 0;
            this->scratch[1] = this->AtomicAddBits(addend) << shift;

            this->context.PostAtomicFetchAdd(world_target,
                &this->scratch[1], this->ScratchDesc(),
                &this->scratch[0], this->ScratchDesc(),
                remote_addr, remote.key, FI_UINT64, true);

            if(flush)
            {
                this->context.DrainCompletions();
            }

            T old_value;
            this->StoreAtomicBits(old_value, this->scratch[0] >> shift);
            return old_value;
        }
        else
        {
            (void)addend; (void)target_rank; (void)target_disp; (void)flush;
            throw std::runtime_error("FetchAndAdd requires sizeof(T) <= 8");
        }
    }

    void Flush(int target_rank) override
    {
        if(target_rank == this->my_agent_rank)
        {
            this->SyncLocal();
            this->ResetStaging();
            return;
        }

        int world_target = this->rank_map[target_rank];
        const OFIRemoteRegion &remote = this->remote_regions[target_rank];
        this->context.PostFencedRDMARead(world_target, this->scratch, 1,
                                         this->ScratchDesc(), remote.addr, remote.key);
        this->context.DrainCompletions();
        this->ResetStaging();
    }

    void QuiesceTarget(int target_rank) override
    {
        if(target_rank == this->my_agent_rank)
        {
            return;
        }
        int world_target = this->rank_map[target_rank];
        const OFIRemoteRegion &remote = this->remote_regions[target_rank];
        // Fenced read: FI_FENCE orders this after all prior transmit operations,
        // and the read's round-trip guarantees remote visibility of prior writes.
        this->context.PostFencedRDMARead(world_target, this->scratch, 1,
                                         this->ScratchDesc(), remote.addr, remote.key);
        this->context.DrainCompletions();
        this->ResetStaging();
    }

    bool SupportsAsyncReallocation() const override
    {
        // Keep asynchronous local resize for native RDM providers such as
        // Frontier's CXI transport. Connected MSG/verbs providers use the
        // pair-synchronized resize protocol, avoiding a stale remote key
        // window when an MR is replaced.
        return not this->context.IsConnectedMode() and this->SupportsLocalResize();
    }

    bool SupportsPersistentSourceRegistration() const override
    {
        // Connected MSG/verbs providers have a large MR key space and benefit
        // substantially from caching send-buffer registrations.  Native RDM
        // providers such as CXI deliberately use staging/temporary MRs to
        // avoid exhausting their constrained provider-key space.
        return this->context.IsConnectedMode();
    }

    void MakeProgress() override
    {
        this->context.MakeProgress();
    }

    void Resize(size_t new_count) override
    {
        if(not this->owns_memory)
        {
            throw std::runtime_error("OFIRemoteMemoryAgent::Resize: cannot resize user-supplied memory");
        }
        this->context.DrainCompletions();
        this->ResetStaging();
        this->ReallocateBuffer(new_count, true);
        this->ExchangeRemoteInfo();
    }

    bool SupportsLocalResize() const override
    {
        return true;
    }

    bool UsesVirtualAddresses() const override
    {
        return this->context.UsesVirtAddr();
    }

    RemoteBufferInfo LocalResize(size_t new_count) override
    {
        if(not this->owns_memory)
        {
            throw std::runtime_error("OFIRemoteMemoryAgent::LocalResize: cannot resize user-supplied memory");
        }
        this->context.DrainCompletions();
        // Reset staging pointer but keep the MR registered to avoid
        // consuming a new provider key slot on the next use.
        this->ResetStaging();
        this->ReallocateBuffer(new_count, true);

        if(this->my_agent_rank >= 0 and this->my_agent_rank < static_cast<int>(this->remote_regions.size()))
        {
            this->remote_regions[this->my_agent_rank].addr = this->context.UsesVirtAddr()
                ? reinterpret_cast<uint64_t>(this->buffer) : 0;
            this->remote_regions[this->my_agent_rank].key = fi_mr_key(this->mr);
        }

        return this->GetLocalRemoteInfo();
    }

    RemoteBufferInfo GetLocalRemoteInfo() const override
    {
        RemoteBufferInfo info;
        info.addr = this->context.UsesVirtAddr() ? reinterpret_cast<uint64_t>(this->buffer) : 0;
        info.rkey = fi_mr_key(this->mr);
        info.count = this->count;
        return info;
    }

    void UpdateRemoteInfo(int peer_rank, const RemoteBufferInfo &info) override
    {
        if(peer_rank < 0 or peer_rank >= static_cast<int>(this->remote_regions.size()))
        {
            throw std::runtime_error("OFIRemoteMemoryAgent::UpdateRemoteInfo: peer rank is out of range");
        }
        this->remote_regions[peer_rank].addr = info.addr;
        this->remote_regions[peer_rank].key = info.rkey;
    }

    void Replace(size_t new_count) override
    {
        if(not this->owns_memory)
        {
            throw std::runtime_error("OFIRemoteMemoryAgent::Replace: cannot replace user-supplied memory");
        }
        this->context.DrainCompletions();
        this->FreeStaging();
        this->ReallocateBuffer(new_count, false);
        this->ExchangeRemoteInfo();
    }

    void Free() override
    {
        if(this->freed)
        {
            return;
        }
        this->context.DrainCompletions();

        this->FreeStaging();

        if(this->scratch_mr)
        {
            this->context.DeregisterMemory(this->scratch_mr);
            this->scratch_mr = nullptr;
        }
        if(this->scratch)
        {
            rma_detail::advise_dontneed(this->scratch, sizeof(T));
            std::free(this->scratch);
            this->scratch = nullptr;
        }
        if(this->mr)
        {
            this->context.DeregisterMemory(this->mr);
            this->mr = nullptr;
        }
        this->ReleaseBuffer();

        for(auto &[key, reg] : this->external_registrations)
        {
            this->context.DeregisterMemory(reg.mr);
        }
        this->external_registrations.clear();

        this->count = 0;
        this->staging_size = 0;
        this->staging_next = 0;
        this->staging_active_target = -1;
        this->freed = true;
    }

    static std::unique_ptr<OFIRemoteMemoryAgent<T>> Create(size_t count, OFIContext &context, MPI_Comm agent_comm,
                                                         MemorySpace space = MemorySpace::Host())
    {
        return std::make_unique<OFIRemoteMemoryAgent<T>>(count, context, agent_comm, space);
    }

    static std::unique_ptr<OFIRemoteMemoryAgent<T>> Create(size_t count, OFIContext &context, const RMAMembers &members,
                                                         MemorySpace space = MemorySpace::Host())
    {
        return std::make_unique<OFIRemoteMemoryAgent<T>>(count, context, members, space);
    }

private:
    size_t count;
    OFIContext &context;
    RMAMembers members;
    MemorySpace space;
    bool buffer_on_device; // the buffer is GPU memory, registered as such
    bool buffer_mapped;    // a Device agent whose provider cannot reach GPU memory: pinned host memory GPUs address
    int my_agent_rank;
    std::vector<int> rank_map;
    std::unique_ptr<T[]> owned_buffer; // a host buffer's storage
    T *buffer;
    fid_mr *mr;
    uint64_t *scratch;
    fid_mr *scratch_mr;
    mutable std::unique_ptr<T[]> staging_storage;
    mutable T *staging;
    mutable fid_mr *staging_mr;
    mutable size_t staging_size;
    mutable size_t staging_next;
    mutable int staging_active_target;
    std::vector<OFIRemoteRegion> remote_regions;

    struct RegisteredMR
    {
        fid_mr *mr;
        void *desc;
    };
    std::unordered_map<uint32_t, RegisteredMR> external_registrations;
    uint32_t next_ext_key;

    bool freed;
    bool owns_memory;

    static constexpr size_t DIRECT_REG_BYTE_THRESHOLD = 8192;

    void *BufferDesc() const { return fi_mr_desc(this->mr); }
    void *ScratchDesc() const { return fi_mr_desc(this->scratch_mr); }
    void *StagingDesc() const { return fi_mr_desc(this->staging_mr); }
    uint64_t BufferKey() const { return fi_mr_key(this->mr); }

    static uint64_t AtomicValueMask()
    {
        if constexpr(sizeof(T) >= sizeof(uint64_t))
        {
            return ~uint64_t{0};
        }
        else
        {
            return (uint64_t{1} << (sizeof(T) * 8)) - 1;
        }
    }

    static uint64_t AtomicBits(const T &value)
    {
        uint64_t bits = 0;
        std::memcpy(&bits, &value, sizeof(T));
        return bits & AtomicValueMask();
    }

    static uint64_t AtomicAddBits(const T &value)
    {
        if constexpr(std::is_integral<T>::value and std::is_signed<T>::value and sizeof(T) < sizeof(uint64_t))
        {
            return static_cast<uint64_t>(static_cast<int64_t>(value)) & AtomicValueMask();
        }
        else
        {
            return AtomicBits(value);
        }
    }

    static void StoreAtomicBits(T &value, uint64_t bits)
    {
        bits &= AtomicValueMask();
        std::memcpy(&value, &bits, sizeof(T));
    }

    static uint64_t AtomicWordAddress(uint64_t addr)
    {
        return addr & ~uint64_t{7};
    }

    static unsigned AtomicWordShift(uint64_t addr)
    {
        return static_cast<unsigned>((addr & uint64_t{7}) * 8);
    }

    void CompareAndSwapLocal(const T &desired, const T &expected, T &old_value, size_t target_disp)
    {
        uint64_t addr = reinterpret_cast<uint64_t>(this->buffer + target_disp);
        const unsigned shift = AtomicWordShift(addr);
        uint64_t *word = reinterpret_cast<uint64_t*>(AtomicWordAddress(addr));
        const uint64_t value_mask = AtomicValueMask();
        const uint64_t mask = value_mask << shift;
        const uint64_t expected_bits = (AtomicBits(expected) << shift) & mask;
        const uint64_t desired_bits = (AtomicBits(desired) << shift) & mask;

        uint64_t observed = __atomic_load_n(word, __ATOMIC_SEQ_CST);
        while((observed & mask) == expected_bits)
        {
            uint64_t replacement = (observed & ~mask) | desired_bits;
            uint64_t compare = observed;
            if(__atomic_compare_exchange_n(word, &compare, replacement, false,
                                           __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST))
            {
                break;
            }
            observed = compare;
        }

        StoreAtomicBits(old_value, (observed & mask) >> shift);
    }

    T FetchAndAddLocal(const T &addend, size_t target_disp)
    {
        uint64_t addr = reinterpret_cast<uint64_t>(this->buffer + target_disp);
        const unsigned shift = AtomicWordShift(addr);
        uint64_t *word = reinterpret_cast<uint64_t*>(AtomicWordAddress(addr));
        const uint64_t value_mask = AtomicValueMask();
        const uint64_t mask = value_mask << shift;
        const uint64_t add_bits = AtomicAddBits(addend);

        uint64_t observed = __atomic_load_n(word, __ATOMIC_SEQ_CST);
        while(true)
        {
            uint64_t old_bits = (observed & mask) >> shift;
            uint64_t new_bits = (old_bits + add_bits) & value_mask;
            uint64_t replacement = (observed & ~mask) | (new_bits << shift);
            uint64_t compare = observed;
            if(__atomic_compare_exchange_n(word, &compare, replacement, false,
                                           __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST))
            {
                break;
            }
            observed = compare;
        }

        T old_value;
        StoreAtomicBits(old_value, (observed & mask) >> shift);
        return old_value;
    }

    void ResetStaging() const
    {
        this->staging_next = 0;
        this->staging_active_target = -1;
    }

    void FreeStaging()
    {
        if(this->staging_mr)
        {
            this->context.DeregisterMemory(this->staging_mr);
            this->staging_mr = nullptr;
        }
        if(this->staging)
        {
            this->staging_storage.reset();
            this->staging = nullptr;
        }
        this->staging_size = 0;
        this->staging_next = 0;
        this->staging_active_target = -1;
    }

    T *AllocateStaging(size_t required_count, int world_target) const
    {
        if(required_count == 0)
        {
            required_count = 1;
        }

        if(this->staging_active_target == -1)
        {
            this->staging_active_target = world_target;
        }
        else if(this->staging_active_target != world_target)
        {
            this->staging_active_target = -2;
        }

        if(required_count > this->staging_size)
        {
            this->EnsureStaging(required_count);
            this->staging_active_target = world_target;
        }

        if(this->staging_next + required_count > this->staging_size)
        {
            this->context.DrainCompletions();
            this->ResetStaging();
            this->staging_active_target = world_target;
            if(required_count > this->staging_size)
            {
                this->EnsureStaging(required_count);
            }
        }

        T *result = this->staging + this->staging_next;
        this->staging_next += required_count;
        return result;
    }

    //! \brief Every member's context rank and region, in one exchange
    void ExchangeMemberInfo()
    {
        struct MemberInfo
        {
            int context_rank;
            OFIRemoteRegion region;
        };
        MemberInfo local_info{};
        MPI_Comm_rank(this->context.GetComm(), &local_info.context_rank);
        local_info.region = this->LocalRegion();

        const int size = this->members.Size();
        std::vector<MemberInfo> all(static_cast<size_t>(size));
        this->members.AllGather(&local_info, sizeof(MemberInfo), all.data());

        this->my_agent_rank = this->members.MyIndex();
        this->rank_map.resize(static_cast<size_t>(size));
        this->remote_regions.resize(static_cast<size_t>(size));
        for(int i = 0; i < size; ++i)
        {
            this->rank_map[static_cast<size_t>(i)] = all[static_cast<size_t>(i)].context_rank;
            this->remote_regions[static_cast<size_t>(i)] = all[static_cast<size_t>(i)].region;
        }
        this->context.EnsureConnected(this->rank_map, this->members.World());
    }

    bool IsInBuffer(const T *ptr, size_t n) const
    {
        auto buf_begin = reinterpret_cast<uintptr_t>(this->buffer);
        auto buf_end = buf_begin + this->count * sizeof(T);
        auto p_begin = reinterpret_cast<uintptr_t>(ptr);
        auto p_end = p_begin + n * sizeof(T);
        return (p_begin >= buf_begin and p_end <= buf_end);
    }

    void EnsureStaging(size_t required_count) const
    {
        if(this->staging and this->staging_size >= required_count)
        {
            return;
        }
        if(this->staging_mr)
        {
            this->context.DrainCompletions();
            this->context.DeregisterMemory(this->staging_mr);
            this->staging_mr = nullptr;
        }
        if(this->staging)
        {
            this->staging_storage.reset();
            this->staging = nullptr;
        }

        size_t new_size = std::max(required_count, this->count);
        if(new_size == 0) new_size = 1;
        if(this->staging_size > 0)
        {
            new_size = std::max(new_size, this->staging_size * 2);
        }
        this->staging_storage = std::make_unique<T[]>(new_size);
        this->staging = this->staging_storage.get();
        this->staging_mr = this->Register(this->staging, new_size * sizeof(T), false);
        this->staging_size = new_size;
        this->staging_next = 0;
    }

    void RegisterUserBuffer(size_t count)
    {
        this->mr = this->Register(this->buffer, std::max<size_t>(count, 1) * sizeof(T), this->buffer_on_device);
        this->AllocateScratch();
    }

    void AllocateAndRegister(size_t count)
    {
        const size_t allocated = std::max<size_t>(count, 1);
        this->buffer = this->AllocateBuffer(allocated);
        this->mr = this->Register(this->buffer, allocated * sizeof(T), this->buffer_on_device);
        this->AllocateScratch();
    }

    void AllocateScratch()
    {
        this->scratch = static_cast<uint64_t*>(std::aligned_alloc(64, 64));
        if(not this->scratch)
        {
            throw std::runtime_error("OFIRemoteMemoryAgent: aligned_alloc failed for scratch");
        }
        this->scratch_mr = this->Register(this->scratch, 64, false);
    }

    //! \brief Registers memory for RMA, as GPU memory (on_device) or host memory
    fid_mr *Register(const void *ptr, size_t bytes, bool on_device) const
    {
        constexpr uint64_t access = FI_REMOTE_READ | FI_REMOTE_WRITE | FI_READ | FI_WRITE;
        void *memory = const_cast<void*>(ptr);
        fid_mr *registered = nullptr;
        if(on_device)
        {
            int device = 0;
            rma_device::IsDevicePointer(ptr, &device);
            const OFIMemoryKind kind = rma_device::NvidiaMemory ? OFIMemoryKind::Cuda : OFIMemoryKind::Rocr;
            registered = this->context.RegisterMemory(memory, bytes, access, kind, device);
        }
        else
        {
            registered = this->context.RegisterMemory(memory, bytes, access);
        }
        if(not registered)
        {
            throw std::runtime_error("OFIRemoteMemoryAgent: fi_mr_reg failed");
        }
        return registered;
    }

    //! \brief A new buffer of n elements (zeroed), where the agent's memory space puts it
    T *AllocateBuffer(size_t n)
    {
        if(this->buffer_on_device)
        {
            return static_cast<T*>(rma_device::Allocate(n * sizeof(T), this->space.device));
        }
        if(this->buffer_mapped)
        {
            return static_cast<T*>(rma_device::AllocateMapped(n * sizeof(T)));
        }
        this->owned_buffer = std::make_unique<T[]>(n);
        return this->owned_buffer.get();
    }

    void ReleaseBuffer()
    {
        if(this->buffer and this->owns_memory)
        {
            if(this->buffer_on_device or this->buffer_mapped)
            {
                rma_device::Free(this->buffer, this->buffer_mapped);
            }
            else
            {
                this->owned_buffer.reset();
            }
        }
        this->buffer = nullptr;
    }

    /*! \brief Moves the buffer to a new one of new_count elements, keeping the first ones (keep). Every registration of
        the old buffer is released before the new one's: providers such as CXI have few keys (ENOKEY). */
    void ReallocateBuffer(size_t new_count, bool keep)
    {
        std::vector<T> saved(keep ? std::min(this->count, new_count) : 0);
        this->CopyElements(saved.data(), this->buffer, saved.size());
        if(this->mr)
        {
            this->context.DeregisterMemory(this->mr);
            this->mr = nullptr;
        }
        this->ReleaseBuffer();
        this->count = 0;

        const size_t allocated = std::max<size_t>(new_count, 1);
        this->buffer = this->AllocateBuffer(allocated);
        this->mr = this->Register(this->buffer, allocated * sizeof(T), this->buffer_on_device);
        this->count = new_count;
        this->CopyElements(this->buffer, saved.data(), saved.size());
    }

    //! \brief Whether ptr (n elements) is GPU memory: this agent's buffer, or a caller's
    bool IsDeviceMemory(const T *ptr, size_t n) const
    {
        return this->IsInBuffer(ptr, n) ? this->buffer_on_device : rma_device::IsDevicePointer(ptr);
    }

    //! \brief Copies n elements between any two of host memory and GPU memory
    void CopyElements(T *dst, const T *src, size_t n) const
    {
        if(n == 0) return;
        if constexpr(rma_device::Available)
        {
            if(this->IsDeviceMemory(dst, n) or this->IsDeviceMemory(src, n))
            {
                if constexpr(std::is_trivially_copyable_v<T>)
                {
                    rma_device::Copy(dst, src, n * sizeof(T));
                    return;
                }
                else
                {
                    throw std::runtime_error("OFIRemoteMemoryAgent: GPU memory holds trivially copyable types only");
                }
            }
        }
        std::copy_n(src, n, dst);
    }

    void RequireHostBuffer(const char *operation) const
    {
        if(this->buffer_on_device)
        {
            throw std::runtime_error(std::string("OFIRemoteMemoryAgent::") + operation +
                                     ": atomics need an agent in host memory (MemorySpace::Host())");
        }
    }

    //! \brief Where a write's data comes from, registered; temp_mr is a registration to release after the write
    struct Source
    {
        const T *data;
        void *desc;
        fid_mr *temp_mr;
    };

    /*! \brief The source of a write of count elements from origin. The data is read in place when it is registered (the
        caller's source_lkey, or this agent's buffer), when it is GPU memory the provider reaches, or when it is large
        enough to register; otherwise (small host data, or GPU memory the provider cannot reach) it is copied into the
        registered host staging. */
    Source PrepareSource(const T *origin, size_t count, int world_target, uint32_t source_lkey) const
    {
        if(source_lkey != 0)
        {
            auto it = this->external_registrations.find(source_lkey);
            if(it == this->external_registrations.end())
            {
                throw std::runtime_error("OFIRemoteMemoryAgent: unknown source_lkey");
            }
            return Source{origin, it->second.desc, nullptr};
        }
        if(this->IsInBuffer(origin, count))
        {
            return Source{origin, this->BufferDesc(), nullptr};
        }
        const size_t bytes = count * sizeof(T);
        const bool on_device = rma_device::IsDevicePointer(origin);
        if(on_device ? this->context.SupportsDeviceMemory() : bytes >= DIRECT_REG_BYTE_THRESHOLD)
        {
            fid_mr *temp_mr = this->Register(origin, bytes, on_device);
            return Source{origin, fi_mr_desc(temp_mr), temp_mr};
        }
        T *staged = this->AllocateStaging(count, world_target);
        this->CopyElements(staged, origin, count);
        return Source{staged, this->StagingDesc(), nullptr};
    }

    //! \brief After the writes from source: flushes them (flush), or waits for them when the source was registered for them
    void FinishSource(const Source &source, int target_rank, bool flush)
    {
        if(flush)
        {
            this->Flush(target_rank);
        }
        else if(source.temp_mr)
        {
            this->context.DrainCompletions();
            this->ResetStaging();
        }
        if(source.temp_mr)
        {
            this->context.DeregisterMemory(source.temp_mr);
        }
    }

    OFIRemoteRegion LocalRegion() const
    {
        OFIRemoteRegion local_info{};
        local_info.addr = this->context.UsesVirtAddr() ? reinterpret_cast<uint64_t>(this->buffer) : 0;
        local_info.key = this->BufferKey();
        return local_info;
    }

    void ExchangeRemoteInfo()
    {
        const OFIRemoteRegion local_info = this->LocalRegion();
        this->remote_regions.resize(static_cast<size_t>(this->members.Size()));
        this->members.AllGather(&local_info, sizeof(OFIRemoteRegion), this->remote_regions.data());
    }

};

#endif // __WITH_OFI

#endif // OFI_REMOTE_MEMORY_AGENT_HPP
