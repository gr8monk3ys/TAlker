# Lecture 1: The Relational Model

A database is an organized collection of data together with the rules it must follow. A database management system, or DBMS, is the program that stores the data, answers questions about it and keeps the rules.

## Relations

In the relational model all data lives in relations, which we draw as tables. A relation has a fixed set of named attributes, the columns, and each attribute has a domain, the set of values it may take. A tuple is one row. A relation is a set, so in theory it has no duplicate rows and no order; SQL tables bend this rule and allow duplicates unless you forbid them.

## Keys

A superkey is any set of attributes that identifies a row uniquely. A candidate key is a superkey from which nothing can be removed without losing uniqueness. We pick one candidate key as the primary key, and the DBMS then refuses rows that repeat it or leave it empty. A natural key already exists in the world, like a car's registration number; a surrogate key is a number the system makes up, and it is safer when real-world identifiers can change.

A foreign key is a column whose values must appear as a key in another table. It is how one row points at another. Referential integrity means that no such pointer dangles: you cannot insert an order for a customer who does not exist. When the row being pointed at is removed, the ON DELETE clause decides what happens. CASCADE removes the dependent rows too, SET NULL clears the pointer, and the default, NO ACTION, refuses the removal.

## Missing values

NULL marks a value that is unknown or does not apply. It is not zero and not an empty string. Any comparison with NULL gives neither true nor false but unknown, so `price = NULL` never matches a row; write `price IS NULL` instead. A WHERE clause keeps only the rows for which the condition is true, so rows that evaluate to unknown are silently left out.

## Relational algebra

Queries can be described with a few operators on relations. Selection keeps the rows that satisfy a condition, projection keeps some of the columns, and the Cartesian product pairs every row of one relation with every row of another. A join is a product followed by a selection. Because each operator takes relations and returns a relation, they can be nested freely, and an optimizer can rearrange them without changing the result.
