# Lecture 11: Replication and Partitioning

## Replication

A replica is a complete copy of the database on another machine. In leader-follower replication all writes go to the leader, which sends its log to the followers; reads can go to any of them. If the leader fails, a follower is promoted, which is called failover.

With synchronous replication the leader waits until a follower has the change before confirming the commit. Nothing is lost when the leader dies, but each write takes longer, and a follower that hangs blocks writing. With asynchronous replication the leader does not wait. That is fast, but the last few commits can disappear during a failover, and a follower may lag behind.

Because of this lag a user can save a comment, reload the page and not see it. To give users a view of their own writes, send the reads that follow a write to the leader for a short time.

## Partitioning

When the data no longer fits on one machine it is split, or sharded. Range partitioning keeps neighboring keys together, which is good for range queries, but if the key is a timestamp, then all new rows land on the same shard: a hot spot. Hash partitioning spreads the rows evenly and gives up efficient range queries.

A good partition key appears in most queries, so that each can be answered by one shard. A query without it has to ask every shard and wait for the slowest one, which is called scatter-gather.

## Transactions across machines

Two-phase commit makes several machines agree. In the prepare phase the coordinator asks everybody whether they can commit, and each participant that says yes writes this to its log and gives up the right to change its mind. In the second phase the coordinator announces the decision. If the coordinator crashes between the two phases, the participants are stuck: they hold their locks and can neither commit nor abort until it returns.

## CAP

When the network splits a system into two halves that cannot talk to each other, it has to choose. It can refuse requests on one side and stay consistent, or answer on both sides and let the copies drift apart. The CAP theorem says that during such a partition it cannot have both consistency and availability. Without a partition there is no such choice, although there is still a trade between consistency and response time.
