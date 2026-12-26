# Lecture 3: Aggregation and Window Functions

## Groups

An aggregate function turns many rows into one value: COUNT, SUM, AVG, MIN and MAX are the standard ones. GROUP BY splits the rows into groups first and computes one value for each. Every column in the SELECT list must then either be in the GROUP BY clause or be inside an aggregate, because otherwise the group has many values for it and the database cannot choose.

WHERE filters rows before they are grouped; HAVING filters the groups afterwards. A condition such as "more than five orders" can only be written with HAVING, since the count does not exist until the groups do.

## Counting

`COUNT(*)` counts rows. `COUNT(phone)` counts only the rows in which the phone number is not NULL, and `COUNT(DISTINCT city)` counts different values. The other aggregates also skip NULLs, so the average of 10, 20 and NULL is 15 and not 10. The sum of no rows at all is NULL, not zero, which is why reports often wrap it in COALESCE.

## Window functions

A window function computes a value from a set of related rows without collapsing them: every input row stays in the result. The OVER clause defines the set. PARTITION BY divides the rows, ORDER BY orders them inside each part, and a frame such as `ROWS BETWEEN 6 PRECEDING AND CURRENT ROW` limits how far the function looks. That frame, applied to AVG over daily sales, gives a seven-day moving average.

RANK gives equal rows the same number and then skips ahead, so two winners are followed by number three. DENSE_RANK does not skip. ROW_NUMBER numbers the rows without regard to ties. To keep the best three products in every category, number the rows with a window partitioned by category and keep the numbers up to three in an outer query.

LAG and LEAD read a value from an earlier or later row, which is the easy way to compute the change from one month to the next.

## Order of evaluation

A query is written in one order and evaluated in another: FROM, WHERE, GROUP BY, HAVING, SELECT, ORDER BY, LIMIT. This is why a column alias defined in the SELECT list cannot be used in the WHERE clause but can be used in ORDER BY.
