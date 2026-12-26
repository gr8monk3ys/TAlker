# Lecture 8: Transactions

A transaction is a group of operations that belongs together. Moving money between two accounts is two updates, and stopping between them would make money vanish.

## ACID

Atomicity means that either all changes of a transaction happen or none do. Consistency means that a transaction takes the database from one state that obeys the rules to another. Isolation means that transactions running at the same time do not see each other's unfinished work. Durability means that once the database has confirmed a commit, the change survives even a power failure.

BEGIN starts a transaction, COMMIT makes its changes permanent and ROLLBACK undoes them. A savepoint marks a place inside a transaction to which you can roll back without giving up all of it.

## What goes wrong without isolation

A dirty read sees a change that another transaction has not committed and may still undo. A non-repeatable read happens when the same row is read twice and has a different value the second time, because somebody committed a change in between. A phantom is a new row that appears when the same search is repeated. A lost update happens when two transactions read a value, both compute a new one from it, and the second write overwrites the first.

Write skew is subtler. Two doctors are on call and at least one has to stay. Both check, both see the other still on duty, and both sign off. Each changed only their own row, so there is no conflicting write, and yet the rule is broken.

## Isolation levels

READ UNCOMMITTED allows everything above. READ COMMITTED, the default in PostgreSQL, prevents dirty reads: each statement sees the data committed before that statement began. REPEATABLE READ gives the whole transaction one fixed picture of the data. SERIALIZABLE guarantees a result that some one-after-the-other order of the transactions could have produced, and it is the only level that rules out write skew.

Stricter levels can cancel a transaction with a serialization error. The application must be prepared to run it again from the start.

## Keep them short

A transaction that stays open while a person thinks about a form holds its locks and prevents old row versions from being cleaned up. Collect the input first, then begin.
