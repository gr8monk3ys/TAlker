# Lecture 7: Query Processing and Optimization

## Join algorithms

A nested loop join takes each row of the outer table and looks for partners in the inner one. It is fine when the outer side is small and the inner side has an index on the join column, and terrible when both are large.

A hash join builds a hash table on the smaller input and then probes it with each row of the larger one. It reads both inputs once, but it works only for equality conditions, and it slows down when the hash table does not fit in memory and has to be split into partitions on disk.

A sort-merge join sorts both inputs on the join column and then walks through them in parallel, like closing a zip. It is attractive when the inputs are already sorted, for example by an index, or when the result has to be sorted anyway.

## Sorting more data than memory

External merge sort reads as much as fits in memory, sorts it and writes it out as a run. It then merges the runs, many at a time, until one is left. Doubling the memory makes the runs longer and allows more of them to be merged at once.

## The optimizer

The same query can be executed in many ways, and the slowest can take thousands of times longer than the best. The optimizer lists candidate plans, estimates the cost of each from statistics and picks the cheapest. It pushes selections down, so that rows are discarded as early as possible, and it chooses the order of the joins.

The statistics are samples: the number of rows, the number of distinct values, the most common values and a histogram. From them it estimates the selectivity of a condition, the fraction of rows that will pass. By default it treats conditions on different columns as independent and multiplies the fractions. For a pair such as city and postal code this is badly wrong, and the estimate comes out far too low.

Statistics grow old. After loading a lot of data, run ANALYZE; otherwise the plans are chosen for the table as it used to be.

## Reading a plan

EXPLAIN shows the chosen plan without running the query. EXPLAIN ANALYZE runs it and shows estimated and real row counts side by side. Look for the lowest step in the tree at which the two differ by a factor of ten or more: that is usually where a slow query went wrong.
