/* RDMA between host and GPU memory with EasyRMA, on one node or on two.

   Every combination of where the data comes from (host or GPU memory) and where it lands (an agent whose buffer is in
   host or GPU memory) is tested. Two ranks; in every round each rank
     1. Puts a pattern into the other rank's inbox agent,
     2. Puts a sequence number into the other's flag agent (host memory), announcing it,
     3. waits for the other's flag, and checks every word of its own inbox: on the GPU, by a kernel launched right
        after the flag arrived, when the inbox is in GPU memory,
     4. Gets its pattern back from the other's inbox, into host or GPU memory, and checks it.
   This is the protocol of STORM's rank queues (payload, then the tail that announces it).

   Only EasyRMA's API is used: RMAFactory, its agents, and MemorySpace.

     srun -N1 -n2 --gpus-per-task=1 ofi_gpu_transfer            two GPUs of one node
     srun -N2 -n2 --ntasks-per-node=1 --gpus-per-task=1 ...     two nodes
   (Slurm with Slingshot: add --network=single_node_vni to the one-node run.)

   Options: --sizes 8,4096,1048576 (bytes)   --rounds 10   --source host|gpu|both   --target host|gpu|both
   Exit status 0 when every word of every round arrived. */
#include <mpi.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include "RMAFactory.hpp"
#include "Pattern.hpp"

int GpuSelect(int localRank); // Gpu.cpp

namespace
{
struct Options
{
    std::vector<size_t> sizes{8, 4096, 1 << 20, 64 << 20};
    int rounds = 10;
    std::vector<bool> sourcesOnGpu{false, true};
    std::vector<bool> targetsOnGpu{false, true};
};

std::vector<bool> Places(const std::string &value)
{
    if(value == "host") return {false};
    if(value == "gpu") return {true};
    if(value == "both") return {false, true};
    throw std::runtime_error("expected host, gpu or both, not " + value);
}

Options ParseOptions(int argc, char **argv)
{
    Options options;
    for(int i = 1; i + 1 < argc; i += 2)
    {
        const std::string arg = argv[i], value = argv[i + 1];
        if(arg == "--sizes")
        {
            options.sizes.clear();
            for(size_t start = 0; start < value.size();)
            {
                const size_t end = std::min(value.find(',', start), value.size());
                options.sizes.push_back(std::max<size_t>(8, std::stoull(value.substr(start, end - start)) / 8 * 8));
                start = end + 1;
            }
        }
        else if(arg == "--rounds") options.rounds = std::stoi(value);
        else if(arg == "--source") options.sourcesOnGpu = Places(value);
        else if(arg == "--target") options.targetsOnGpu = Places(value);
        else throw std::runtime_error("unknown option " + arg);
    }
    if(argc % 2 == 0) throw std::runtime_error(std::string("option ") + argv[argc - 1] + " has no value");
    return options;
}

const char *Where(bool onGpu)
{
    return onGpu ? "GPU" : "host";
}

//! \brief The example's own memory, which it Puts from and Gets into: host or GPU
class LocalBuffer
{
public:
    LocalBuffer(bool onGpu, size_t words) : onGpu(onGpu), host(onGpu ? 0 : words)
    {
        this->gpu = onGpu ? static_cast<uint64_t *>(GpuAllocate(words * 8)) : nullptr;
    }

    ~LocalBuffer()
    {
        if(this->gpu) GpuFree(this->gpu);
    }

    LocalBuffer(const LocalBuffer &) = delete;
    LocalBuffer &operator=(const LocalBuffer &) = delete;

    uint64_t *Data()
    {
        return this->onGpu ? this->gpu : this->host.data();
    }

    const bool onGpu;

private:
    std::vector<uint64_t> host;
    uint64_t *gpu = nullptr;
};

void WritePattern(uint64_t *data, bool onGpu, size_t words, int sender, int round)
{
    if(onGpu)
    {
        GpuWritePattern(data, words, sender, round);
        return;
    }
    for(size_t i = 0; i < words; ++i)
    {
        data[i] = Pattern(sender, round, i);
    }
}

long long CountMismatches(const uint64_t *data, bool onGpu, size_t words, int sender, int round)
{
    if(onGpu)
    {
        return GpuCountMismatches(data, words, sender, round);
    }
    long long wrong = 0;
    for(size_t i = 0; i < words; ++i)
    {
        wrong += data[i] != Pattern(sender, round, i);
    }
    return wrong;
}

//! \brief Bytes that never arrive keep this value
void Poison(uint64_t *data, bool onGpu, size_t words)
{
    if(onGpu) GpuFill(data, 0xA5, words * 8);
    else std::memset(data, 0xA5, words * 8);
}

//! \brief Puts round's pattern of words into the peer's inbox, announces it, and counts the wrong words of the own inbox
long long Exchange(RemoteMemoryAgent<uint64_t> &inbox, RemoteMemoryAgent<uint64_t> &flag, uint64_t &sequence,
                   LocalBuffer &source, bool targetOnGpu, size_t words, int rank, int peer, int round)
{
    WritePattern(source.Data(), source.onGpu, words, rank, round);
    MPI_Barrier(MPI_COMM_WORLD);
    inbox.Put(source.Data(), words, peer, 0);
    ++sequence;
    flag.Put(&sequence, 1, peer, 0);
    const volatile uint64_t *arrived = flag.GetLocalPointer();
    while(*arrived < sequence)
    {
        flag.MakeProgress();
    }
    const long long wrong = CountMismatches(inbox.GetLocalPointer(), targetOnGpu, words, peer, round);
    MPI_Barrier(MPI_COMM_WORLD);
    return wrong;
}

/*! \brief The inbox after each way of reallocating it: Resize keeps the contents and peers write into the new buffer;
    LocalResize does the same with the new address sent by the caller (UpdateRemoteInfo); Replace drops the contents. */
long long CheckReallocation(RemoteMemoryAgent<uint64_t> &flag, uint64_t &sequence, bool sourceOnGpu, bool targetOnGpu,
                            int rank, int peer)
{
    const size_t words = 1024;
    auto inbox = RMAFactory::CreateResizable<uint64_t>(RDMA_Type::OFI_RDMA, words, MPI_COMM_WORLD,
        targetOnGpu ? MemorySpace::Device() : MemorySpace::Host());
    LocalBuffer source(sourceOnGpu, 4 * words);
    long long wrong[7] = {};
    wrong[0] = Exchange(*inbox, flag, sequence, source, targetOnGpu, words, rank, peer, 100);

    inbox->Resize(2 * words);
    wrong[1] = CountMismatches(inbox->GetLocalPointer(), targetOnGpu, words, peer, 100); // kept
    wrong[2] = Exchange(*inbox, flag, sequence, source, targetOnGpu, 2 * words, rank, peer, 101);

    const RemoteBufferInfo mine = inbox->LocalResize(3 * words);
    RemoteBufferInfo theirs;
    MPI_Sendrecv(&mine, sizeof(mine), MPI_BYTE, peer, 0, &theirs, sizeof(theirs), MPI_BYTE, peer, 0, MPI_COMM_WORLD,
                 MPI_STATUS_IGNORE);
    inbox->UpdateRemoteInfo(peer, theirs);
    wrong[3] = CountMismatches(inbox->GetLocalPointer(), targetOnGpu, 2 * words, peer, 101); // kept
    wrong[4] = Exchange(*inbox, flag, sequence, source, targetOnGpu, 3 * words, rank, peer, 102);

    inbox->Replace(4 * words);
    wrong[5] = Exchange(*inbox, flag, sequence, source, targetOnGpu, 4 * words, rank, peer, 103);
    long long total = 0;
    for(const long long count : wrong)
    {
        total += count;
    }
    if(total != 0)
    {
        std::fprintf(stderr, "rank %d: wrong words: first %lld | Resize: kept %lld, new %lld | LocalResize: kept %lld, "
                     "new %lld | Replace: new %lld\n", rank, wrong[0], wrong[1], wrong[2], wrong[3], wrong[4], wrong[5]);
    }
    return total;
}
} // namespace

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank = 0, size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    bool passed = true;
    try
    {
        if(size != 2)
        {
            throw std::runtime_error("run with exactly 2 ranks");
        }
        const Options options = ParseOptions(argc, argv);
        const int peer = 1 - rank;
        const size_t maxWords = *std::max_element(options.sizes.begin(), options.sizes.end()) / 8;

        MPI_Comm node;
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
        int localRank = 0, localSize = 0;
        MPI_Comm_rank(node, &localRank);
        MPI_Comm_size(node, &localSize);
        MPI_Comm_free(&node);
        const int device = GpuSelect(localRank);
        char host[MPI_MAX_PROCESSOR_NAME];
        int length = 0;
        MPI_Get_processor_name(host, &length);
        std::printf("rank %d on %s, GPU %d, peer on %s\n", rank, host, device,
                    localSize == 2 ? "this node" : "another node");
        std::fflush(stdout);

        RMAFactory::Initialize(RDMA_Type::OFI_RDMA, MPI_COMM_WORLD);
        {
            auto flag = RMAFactory::Create<uint64_t>(RDMA_Type::OFI_RDMA, 1, MPI_COMM_WORLD);
            const volatile uint64_t *arrived = flag->GetLocalPointer();
            uint64_t sequence = 0;
            for(const bool targetOnGpu : options.targetsOnGpu)
            {
                auto inbox = RMAFactory::Create<uint64_t>(RDMA_Type::OFI_RDMA, maxWords, MPI_COMM_WORLD,
                    targetOnGpu ? MemorySpace::Device() : MemorySpace::Host());
                for(const bool sourceOnGpu : options.sourcesOnGpu)
                {
                    LocalBuffer source(sourceOnGpu, maxWords), back(sourceOnGpu, maxWords);
                    for(const size_t bytes : options.sizes)
                    {
                        const size_t words = bytes / 8;
                        long long wrong[2] = {0, 0}; // in the inbox, and got back
                        double putSeconds = 0;
                        for(int round = 0; round < options.rounds; ++round)
                        {
                            WritePattern(source.Data(), sourceOnGpu, words, rank, round);
                            Poison(inbox->GetLocalPointer(), targetOnGpu, words);
                            Poison(back.Data(), sourceOnGpu, words);
                            MPI_Barrier(MPI_COMM_WORLD);

                            const auto start = std::chrono::steady_clock::now();
                            inbox->Put(source.Data(), words, peer, 0);
                            if(round > 0) // the first round also registers memory for the first time
                            {
                                putSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                            }
                            ++sequence;
                            flag->Put(&sequence, 1, peer, 0);

                            const auto waitStart = std::chrono::steady_clock::now();
                            while(*arrived != sequence)
                            {
                                flag->MakeProgress();
                                if(std::chrono::steady_clock::now() - waitStart > std::chrono::seconds(60))
                                {
                                    throw std::runtime_error("the peer's flag did not arrive within 60 s");
                                }
                            }
                            wrong[0] += CountMismatches(inbox->GetLocalPointer(), targetOnGpu, words, peer, round);

                            inbox->Get(back.Data(), words, peer, 0); // what this rank put there
                            wrong[1] += CountMismatches(back.Data(), sourceOnGpu, words, rank, round);
                            MPI_Barrier(MPI_COMM_WORLD); // the peer reads this inbox until here
                        }
                        long long total[2] = {0, 0};
                        MPI_Allreduce(wrong, total, 2, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
                        passed = passed and total[0] == 0 and total[1] == 0;
                        if(rank == 0)
                        {
                            const double perPut = putSeconds / std::max(1, options.rounds - 1);
                            std::printf("%-4s -> %-4s %10zu B x %d: Put %s, Get %s   %9.2f us per Put, %6.2f GB/s\n",
                                        Where(sourceOnGpu), Where(targetOnGpu), bytes, options.rounds,
                                        total[0] == 0 ? "OK" : "FAILED", total[1] == 0 ? "OK" : "FAILED",
                                        1e6 * perPut, bytes / perPut / 1e9);
                            std::fflush(stdout);
                        }
                    }
                }
            }
            for(const bool targetOnGpu : options.targetsOnGpu)
            {
                for(const bool sourceOnGpu : options.sourcesOnGpu)
                {
                    long long wrong = CheckReallocation(*flag, sequence, sourceOnGpu, targetOnGpu, rank, peer);
                    long long total = 0;
                    MPI_Allreduce(&wrong, &total, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
                    passed = passed and total == 0;
                    if(rank == 0)
                    {
                        std::printf("%-4s -> %-4s Resize, LocalResize, Replace: %s\n", Where(sourceOnGpu),
                                    Where(targetOnGpu), total == 0 ? "OK" : "FAILED");
                        std::fflush(stdout);
                    }
                }
            }
            MPI_Barrier(MPI_COMM_WORLD);
        }
        RMAFactory::Finalize(RDMA_Type::OFI_RDMA);
    }
    catch(const std::exception &e)
    {
        std::fprintf(stderr, "rank %d: %s\n", rank, e.what());
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
    if(rank == 0)
    {
        std::printf("%s\n", passed ? "PASSED" : "FAILED");
    }
    MPI_Finalize();
    return passed ? 0 : 1;
}
