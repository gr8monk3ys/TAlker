# Lecture 9: Concurrency Control

## Locks

A shared lock allows reading, and many transactions can hold one on the same row. An exclusive lock allows writing, and only one can hold it, with no shared locks beside it.

Two-phase locking has a growing phase, in which a transaction only acquires locks, and a shrinking phase, in which it only releases them. This is enough to make the result serializable. In the strict variant all exclusive locks are kept until the end, so that nobody builds on a change that is later rolled back.

## Deadlock

Transaction one holds row A and wants row B; transaction two holds B and wants A. Neither can ever continue. The database notices the cycle in its waits-for graph, picks one of the two as the victim and rolls it back. Applications avoid most deadlocks by always touching rows in the same order, for example sorted by primary key.

## Granularity

Locking single rows permits the most parallel work, but a million row locks cost memory. Locking the table is cheap but stops everybody. An intention lock on the table announces that some of its rows are locked, so that a request for the whole table can be refused without looking at each row.

## Multiversion concurrency control

With MVCC an update does not overwrite the row but adds a new version of it. Each transaction reads from a snapshot, the versions that were committed when it started. The important consequence is that readers never block writers and writers never block readers. Two writers of the same row still have to wait for each other.

Old versions pile up. In PostgreSQL the VACUUM process removes those that no running transaction can still see. If it cannot keep up, tables grow and scans get slower, which is known as bloat.

## Optimistic control

If conflicts are rare, a transaction can work without locks and check at the end whether anybody interfered. Applications do this with a version column: the update says `WHERE id = 7 AND version = 3`, and if no row was changed, somebody else was faster and the user has to reload. With pessimistic control you lock first, using SELECT ... FOR UPDATE, and the others wait.
