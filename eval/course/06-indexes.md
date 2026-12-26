# Lecture 6: Indexes

Without an index the database has to read the entire table to find a row. An index is a second, much smaller structure that is kept in order and leads to the rows.

## B+ trees

The default index is a B+ tree. All entries sit in the leaves, the inner nodes only direct the search, and the leaves are linked so that a range can be read from left to right. Every path from the root to a leaf has the same length. With several hundred children per node, a tree of height three or four is enough for hundreds of millions of rows, so a lookup costs only a handful of page reads.

When a leaf is full, an insertion splits it in two and pushes a separator key up to the parent. If the root itself splits, the tree becomes one level taller. That is the only way it grows in height.

## Hash indexes

A hash index computes a bucket number from the key. It finds an exact value quickly, but because hashing destroys the order it cannot help with ranges, sorting or prefixes.

## Composite indexes

An index on several columns is sorted by the first one, then by the second within the first. An index on (last_name, first_name) helps to find a last name, or a last name together with a first name, but not a first name on its own, just as a phone book does not help to find everybody called Maria. Put columns tested for equality before the column tested for a range.

## Covering indexes

If an index contains every column a query needs, the table does not have to be visited at all. PostgreSQL calls this an index-only scan, and INCLUDE adds such passenger columns without making them part of the key.

## When an index is not used

Wrapping the column in a function, as in `WHERE lower(email) = 'x'`, hides it from an ordinary index; create an index on the expression instead. A pattern that starts with a wildcard, like `'%son'`, cannot use the order either. And if a condition matches a large part of the table, reading everything in sequence is cheaper than jumping around, so the optimizer ignores the index on purpose.

## The price

Every index has to be updated on each insert, and on updates of its columns, and it takes up space. A table that is written often and rarely read should have few of them. Unused indexes are pure cost, and the statistics views show which ones those are.
