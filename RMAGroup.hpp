#ifndef RMA_GROUP_HPP
#define RMA_GROUP_HPP

#ifdef __WITH_MPI

#include "RMAFactory.hpp"
#include "RMAMembers.hpp"
#include "DistributedMutex.hpp"

#include <memory>
#include <stdexcept>
#include <vector>

/*! \brief Ranks that share RMA objects, and the factory of those objects: windows (agents) and mutexes. A group holds
    what its backend needs for them, once: MPI RMA and verbs a communicator of the members, OFI only the members' world
    ranks. Any subset of a world communicator's ranks may form a group; creating one is collective over its members only,
    so a rank in several groups that share ranks must create them in one global order (for instance, pairs in
    increasing peer rank). Members are indexed 0..Size()-1 in increasing world rank. */
class RMAGroup
{
public:
    //! \brief These ranks of world (every member passes the same set, this rank among them); collective over them
    static std::shared_ptr<RMAGroup> Create(RDMA_Type type, MPI_Comm world, const std::vector<int> &memberWorldRanks)
    {
        type = Resolve(type);
        RMAMembers subset(world, memberWorldRanks);
        if(not NeedsCommunicator(type))
        {
            return std::shared_ptr<RMAGroup>(new RMAGroup(type, subset, MPI_COMM_NULL));
        }
        std::vector<int> ranks(static_cast<std::size_t>(subset.Size()));
        for(int i = 0; i < subset.Size(); ++i)
        {
            ranks[static_cast<std::size_t>(i)] = subset.WorldRank(i);
        }
        MPI_Group worldGroup;
        MPI_Group group;
        MPI_Comm_group(world, &worldGroup);
        MPI_Group_incl(worldGroup, subset.Size(), ranks.data(), &group);
        MPI_Comm comm = MPI_COMM_NULL;
        MPI_Comm_create_group(world, group, CreateTag, &comm);
        MPI_Group_free(&group);
        MPI_Group_free(&worldGroup);
        // the new communicator ranks the members as the group did: in increasing world rank
        return std::shared_ptr<RMAGroup>(new RMAGroup(type, RMAMembers(comm, world, std::move(ranks)), comm));
    }

    //! \brief The ranks of comm, which the caller keeps alive while the group's objects live
    static std::shared_ptr<RMAGroup> Of(RDMA_Type type, MPI_Comm comm)
    {
        return std::shared_ptr<RMAGroup>(new RMAGroup(Resolve(type), RMAMembers(comm), MPI_COMM_NULL));
    }

    RMAGroup(const RMAGroup &) = delete;
    RMAGroup &operator=(const RMAGroup &) = delete;

    ~RMAGroup()
    {
        if(this->ownedComm != MPI_COMM_NULL)
        {
            int finalized = 0;
            MPI_Finalized(&finalized);
            if(not finalized)
            {
                MPI_Comm_free(&this->ownedComm);
            }
        }
    }

    RDMA_Type Type() const
    {
        return this->type;
    }

    int Size() const
    {
        return this->members.Size();
    }

    int MyIndex() const
    {
        return this->members.MyIndex();
    }

    int WorldRank(int index) const
    {
        return this->members.WorldRank(index);
    }

    const RMAMembers &Members() const
    {
        return this->members;
    }

    void Barrier() const
    {
        this->members.Barrier();
    }

    //! \brief Every member's bytes, in member order, into all (Size() * bytes); collective
    void AllGather(const void *local, std::size_t bytes, void *all) const
    {
        this->members.AllGather(local, bytes, all);
    }

    //! \brief A window of count elements on every member, in space (collective)
    template<typename T>
    std::unique_ptr<RemoteMemoryAgent<T>> CreateWindow(std::size_t count, MemorySpace space = MemorySpace::Host()) const
    {
        return RMAFactory::Create<T>(this->type, count, this->members, space);
    }

    //! \brief A window that can be resized or replaced later (on verbs systems: MPI RMA, see RMAFactory)
    template<typename T>
    std::unique_ptr<RemoteMemoryAgent<T>> CreateResizableWindow(std::size_t count,
                                                                MemorySpace space = MemorySpace::Host()) const
    {
        return RMAFactory::CreateResizable<T>(this->type, count, this->members, space);
    }

    //! \brief A window over every member's own buffer (collective)
    template<typename T>
    std::unique_ptr<RemoteMemoryAgent<T>> CreateWindowOver(T *buffer, std::size_t count) const
    {
        return RMAFactory::CreateOver<T>(this->type, buffer, count, this->members);
    }

    //! \brief A lock of the two members of a pair (collective)
    std::unique_ptr<DistributedMutex> CreateMutex() const
    {
        if(this->Size() != 2)
        {
            throw std::runtime_error("RMAGroup::CreateMutex: a mutex is shared by two members");
        }
        return std::make_unique<DistributedMutex>(this->members, this->type);
    }

private:
    RMAGroup(RDMA_Type type, const RMAMembers &members, MPI_Comm ownedComm)
        : type(type), members(members), ownedComm(ownedComm)
    {
    }

    static RDMA_Type Resolve(RDMA_Type type)
    {
        return type == RDMA_Type::AUTO_RDMA ? RMAFactory::ResolveAutoRDMA() : type;
    }

    //! \brief MPI RMA and verbs agents are created over a communicator; OFI's exchange through the world's
    static bool NeedsCommunicator(RDMA_Type type)
    {
        return type != RDMA_Type::OFI_RDMA;
    }

    //! \brief The tag MPI_Comm_create_group uses on the world communicator
    static constexpr int CreateTag = RMAMembers::ExchangeTag + 1;

    RDMA_Type type;
    RMAMembers members;
    MPI_Comm ownedComm;
};

#endif // __WITH_MPI

#endif // RMA_GROUP_HPP
