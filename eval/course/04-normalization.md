# Lecture 4: Database Design and Normalization

## From a description to tables

We first draw an entity-relationship diagram. Entities become tables, and their properties become columns. A one-to-many relationship becomes a foreign key on the "many" side. A many-to-many relationship, such as students and courses, needs a table of its own, called a junction table, whose primary key combines the two foreign keys. Facts about the pair, such as the grade, go in that table too.

## Why redundancy hurts

Suppose the order table repeats the customer's address in each row. When the customer moves, every one of those rows must be changed, and forgetting one leaves two different addresses: an update anomaly. A customer without orders cannot be stored at all: an insertion anomaly. Removing the last order also loses the address: a deletion anomaly.

## Functional dependencies

We write A -> B when rows that agree on A always agree on B. Dependencies come from the meaning of the data, not from looking at today's rows; the rows can only prove that a dependency does not hold.

## Normal forms

A table is in first normal form when every field holds a single value, not a list. It is in second normal form when, in addition, no column depends on only part of a composite key. It is in third normal form when no column depends on another column that is not a key: if the table stores the postal code and also the city that follows from it, the city should move out. The rule of thumb is that every column depends on the key, the whole key, and nothing but the key.

Boyce-Codd normal form is slightly stricter: the left side of every dependency must be a superkey. Every table can be brought into third normal form without losing any dependency, but for Boyce-Codd normal form that is not always possible.

## Splitting safely

A decomposition is lossless when joining the pieces gives back exactly the original rows. This holds when the columns the two pieces share are a key of at least one of them. A careless split produces rows that were never there.

## When to stop

Normalized tables need more joins to read. Data warehouses, which are loaded once and read many times, often accept redundancy on purpose. Denormalize only after measuring, and only when something keeps the copies in step.
