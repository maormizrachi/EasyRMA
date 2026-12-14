#ifndef OFI_CONTEXT_HPP
#define OFI_CONTEXT_HPP

#ifdef __WITH_OFI

#include <rdma/fabric.h>
#include <rdma/fi_domain.h>
#include <rdma/fi_endpoint.h>
#include <rdma/fi_rma.h>
#include <rdma/fi_atomic.h>
#include <rdma/fi_cm.h>
#include <rdma/fi_eq.h>
#include <rdma/fi_errno.h>
#include <mpi.h>
#include <vector>
#include <string>
#include <cstdint>
#include <stdexcept>

struct OFIRemoteRegion
{
    uint64_t addr;
    uint64_t key;
};

//! \brief Where a registered buffer lives: host memory, or a GPU's (libfabric FI_HMEM: ROCm, CUDA, Level Zero)
enum class OFIMemoryKind
{
    Host,
    Rocr,
    Cuda,
    Ze
};

class OFIContext
{
public:
    static constexpr int DEFAULT_CQ_SIZE = 4096;

    /*! device_memory: choose a provider that also reads and writes GPU memory (FI_HMEM), so that buffers registered
        with a device OFIMemoryKind can be the source or the target of RMA. Collective; throws if no provider can. */
    OFIContext(MPI_Comm comm, const std::string &provider_name = "", bool device_memory = false);

    ~OFIContext();

    //! \brief Collective: whether every rank has a provider (that also moves GPU memory, with device_memory)
    static bool HasUsableProvider(const std::string &provider_name = "",
                                  MPI_Comm comm = MPI_COMM_NULL, bool device_memory = false);

    fid_domain *GetDomain() const { return this->domain; }
    fid_ep *GetEP() const { return this->ep; }
    fid_ep *GetEP(int target_rank) const;
    bool IsConnectedMode() const { return this->connected_mode; }
    fid_cq *GetCQ() const { return this->cq; }
    MPI_Comm GetComm() const { return this->comm; }
    int GetRank() const { return this->rank; }
    int GetSize() const { return this->size; }
    size_t GetInjectSize() const { return this->inject_size; }
    bool NeedsMREndpoint() const { return this->mr_endpoint; }
    int GetMRMode() const { return this->mr_mode; }
    bool UsesVirtAddr() const { return (this->mr_mode & FI_MR_VIRT_ADDR) != 0; }
    bool SupportsDeviceMemory() const { return (this->extra_caps & FI_HMEM) != 0; }

    fi_addr_t GetPeerAddr(int world_rank) const;

    fid_mr *RegisterMemory(void *buf, size_t bytes, uint64_t access);
    //! \brief device: the CUDA device, or fi_hmem_ze_device() for Level Zero; ROCr takes it from the pointer
    fid_mr *RegisterMemory(void *buf, size_t bytes, uint64_t access, OFIMemoryKind kind, int device = 0);
    void DeregisterMemory(fid_mr *mr);

    /*! extra_flags: e.g. FI_DELIVERY_COMPLETE, so that the completion means the data is in the target's memory (a
        GPU's included) and a later write that announces it cannot be seen first */
    void PostRDMAWrite(int target_rank, const void *local_addr, size_t bytes,
                       void *desc, uint64_t remote_addr, uint64_t rkey, bool signaled = true,
                       uint64_t extra_flags = 0);

    void PostInjectWrite(int target_rank, const void *local_addr, size_t bytes,
                         uint64_t remote_addr, uint64_t rkey);

    void PostRDMARead(int target_rank, void *local_addr, size_t bytes,
                      void *desc, uint64_t remote_addr, uint64_t rkey, bool signaled = true);

    void PostFencedRDMARead(int target_rank, void *local_addr, size_t bytes,
                            void *desc, uint64_t remote_addr, uint64_t rkey);

    void PostAtomicCAS(int target_rank,
                       const void *swap_val, void *swap_desc,
                       const void *compare_val, void *compare_desc,
                       void *result, void *result_desc,
                       uint64_t remote_addr, uint64_t rkey,
                       enum fi_datatype dtype, bool signaled = true);

    void PostAtomicFetchAdd(int target_rank,
                            const void *addend, void *addend_desc,
                            void *result, void *result_desc,
                            uint64_t remote_addr, uint64_t rkey,
                            enum fi_datatype dtype, bool signaled = true);

    int PollCompletions(int max = 1);
    void DrainCompletions();
    void MakeProgress();

    void EnsureConnected(const std::vector<int> &peer_world_ranks, MPI_Comm exchange_comm);

    void Free();

private:
    MPI_Comm comm;
    int rank, size;
    fi_info *fi;
    fid_fabric *fabric;
    fid_domain *domain;
    fid_cq *cq;
    fid_av *av;
    fid_ep *ep;
    size_t inject_size;
    int mr_mode;
    bool mr_endpoint;
    uint64_t mr_key_counter;
    int cq_size;
    int outstanding;
    int live_mr_count;
    bool freed;
    bool connected_mode;
    uint64_t extra_caps; // FI_HMEM when the context moves device memory

    std::vector<fi_addr_t> peer_addrs;
    std::vector<bool> peer_connected;

    fid_pep *pep;
    fid_eq *eq;
    std::vector<fid_ep*> peer_eps;

    void SetupFabric(const std::string &provider_name);
    void ExchangeAddresses();
    void EstablishConnections();
    fid_ep *CreateBoundEndpoint(fi_info *ep_info);
    void BindMemoryToEndpoint(fid_mr *mr, fid_ep *target_ep);
    void BindMemoryToEndpoints(fid_mr *mr);
    void EnsureCQSpace();

    fid_ep *ResolveEP(int target_rank) const;
    fi_addr_t ResolveAddr(int target_rank) const;
};

#endif // __WITH_OFI

#endif // OFI_CONTEXT_HPP
