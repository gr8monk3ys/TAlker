# Lecture 2: Joins and Subqueries

Data that belongs together is often spread over several tables. A join puts it back together at query time.

## Inner and outer joins

An inner join returns only pairs of rows that match the join condition. A customer who never ordered anything therefore disappears from `customers JOIN orders`. A left outer join keeps every row of the left table and fills the columns of the right table with NULL when there is no partner. A right outer join does the same for the right table, and a full outer join for both.

To list the rows without a partner, use a left join and keep the rows where the right-hand key is NULL. This pattern is called an anti-join. `NOT EXISTS` with a correlated subquery expresses the same thing and is usually just as fast.

## A common mistake

A condition on the right table belongs in the ON clause of a left join, not in the WHERE clause. In the WHERE clause it throws away the rows that were filled with NULL, and the outer join quietly turns into an inner join.

## Joining a table to itself

A self-join uses the same table twice under two aliases. The classic example is an employee table in which each row stores the number of the manager: joining the table to itself puts the name of each employee next to the name of the boss.

## Subqueries

A subquery is a query inside another query. An uncorrelated subquery can be run once on its own. A correlated subquery refers to the row of the outer query, so conceptually it runs again for each of them, although a good optimizer rewrites it as a join.

Be careful with `NOT IN`. If the list produced by the subquery contains a single NULL, the comparison is never true and the whole query returns nothing. `NOT EXISTS` does not have this problem.

## Common table expressions

A WITH clause gives a subquery a name, which makes long queries readable from top to bottom. A recursive common table expression refers to itself and can walk a hierarchy of unknown depth, such as all the parts inside a part or everybody below a given manager.
