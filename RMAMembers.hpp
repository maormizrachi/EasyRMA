#ifndef RMA_MEMBERS_HPP
#define RMA_MEMBERS_HPP

#ifdef __WITH_MPI

#include <mpi.h>
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <vector>

/*! \brief The ranks an RMA object is shared by, indexed 0..Size()-1: the ranks of a communicator, or a subset of a world
    communicator's ranks that has no communicator of its own (indexed in increasing world rank). Its exchanges are
    collective over the members only; a subset's are messages on the world communicator, so creating one needs no
    communicator. A rank taking part in several subsets that share ranks must exchange in each in one global order
    (say, by their member lists), as with any blocking pairwise exchange. */
class RMAMembers
{
public:
    //! \brief The ranks of comm (MPI_COMM_NULL: none)
    explicit RMAMembers(MPI_Comm comm = MPI_COMM_NULL) : comm_(comm), world_(comm), myIndex_(0)
    {
        if(comm == MPI_COMM_NULL)
        {
            return;
        }
        int size = 0;
        MPI_Comm_size(comm, &size);
        MPI_Comm_rank(comm, &this->myIndex_);
        this->worldRanks_.resize(static_cast<std::size_t>(size));
        for(int i = 0; i < size; ++i)
        {
            this->worldRanks_[static_cast<std::size_t>(i)] = i;
        }
    }

    //! \brief The ranks of comm, which are these ranks of world (in comm's rank order)
    RMAMembers(MPI_Comm comm, MPI_Comm world, std::vector<int> worldRanks)
        : comm_(comm), world_(world), worldRanks_(std::move(worldRanks)), myIndex_(0)
    {
        MPI_Comm_rank(comm, &this->myIndex_);
    }

    //! \brief These ranks of world (every member passes the same set); this rank must be one of them
    RMAMembers(MPI_Comm world, std::vector<int> worldRanks)
        : comm_(MPI_COMM_NULL), world_(world), worldRanks_(std::move(worldRanks)), myIndex_(-1)
    {
        std::sort(this->worldRanks_.begin(), this->worldRanks_.end());
        this->worldRanks_.erase(std::unique(this->worldRanks_.begin(), this->worldRanks_.end()), this->worldRanks_.end());
        int me = 0;
        MPI_Comm_rank(world, &me);
        const auto it = std::lower_bound(this->worldRanks_.begin(), this->worldRanks_.end(), me);
        if(it == this->worldRanks_.end() or *it != me)
        {
            throw std::runtime_error("RMAMembers: this rank is not among the members");
        }
        this->myIndex_ = static_cast<int>(it - this->worldRanks_.begin());
    }

    int Size() const
    {
        return static_cast<int>(this->worldRanks_.size());
    }

    int MyIndex() const
    {
        return this->myIndex_;
    }

    //! \brief The members' communicator: MPI_COMM_NULL for a subset of a world communicator
    MPI_Comm Comm() const
    {
        return this->comm_;
    }

    //! \brief The communicator WorldRank() refers to: the members' own, or the world they are a subset of
    MPI_Comm World() const
    {
        return this->world_;
    }

    int WorldRank(int index) const
    {
        return this->worldRanks_[static_cast<std::size_t>(index)];
    }

    //! \brief Every member's `bytes` bytes, in member order, into all (Size() * bytes)
    void AllGather(const void *local, std::size_t bytes, void *all) const
    {
        if(this->comm_ != MPI_COMM_NULL)
        {
            MPI_Allgather(local, static_cast<int>(bytes), MPI_BYTE, all, static_cast<int>(bytes), MPI_BYTE, this->comm_);
            return;
        }
        char *out = static_cast<char *>(all);
        std::memcpy(out + static_cast<std::size_t>(this->myIndex_) * bytes, local, bytes);
        std::vector<MPI_Request> requests;
        requests.reserve(2 * this->worldRanks_.size());
        for(int i = 0; i < this->Size(); ++i)
        {
            if(i == this->myIndex_)
            {
                continue;
            }
            requests.emplace_back();
            MPI_Irecv(out + static_cast<std::size_t>(i) * bytes, static_cast<int>(bytes), MPI_BYTE, this->WorldRank(i),
                      ExchangeTag, this->world_, &requests.back());
            requests.emplace_back();
            MPI_Isend(local, static_cast<int>(bytes), MPI_BYTE, this->WorldRank(i), ExchangeTag, this->world_,
                      &requests.back());
        }
        MPI_Waitall(static_cast<int>(requests.size()), requests.data(), MPI_STATUSES_IGNORE);
    }

    //! \brief No member goes on before every member arrived
    void Barrier() const
    {
        if(this->comm_ != MPI_COMM_NULL)
        {
            MPI_Barrier(this->comm_);
            return;
        }
        const char mine = 0;
        std::vector<char> all(this->worldRanks_.size());
        this->AllGather(&mine, 1, all.data());
    }

    //! \brief The tag of a subset's exchanges on its world communicator
    static constexpr int ExchangeTag = 31000;

private:
    MPI_Comm comm_;
    MPI_Comm world_;
    std::vector<int> worldRanks_;
    int myIndex_;
};

#endif // __WITH_MPI

#endif // RMA_MEMBERS_HPP
