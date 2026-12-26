# Lecture 12: Security, and the Team Project

## SQL injection

If a program pastes user input into the text of a query, an attacker can type SQL instead of a name and read or destroy the database. The cure is a parameterized query: the statement and the values travel separately, so a value can never become code. Escaping quotes by hand is error-prone and not accepted in this course.

## Privileges

GRANT and REVOKE decide who may do what. Give each program its own role with only the rights it needs, so that a reporting tool can read but not delete. A view can show some columns or rows of a table and hide the rest, and access can then be granted on the view alone. Row-level security attaches a condition to the table itself, for example that tenants see only their own rows.

## Passwords

Never store passwords as plain text, and do not encrypt them either, since whoever finds the key can read them all. Store a salted hash made with a deliberately slow function such as bcrypt or Argon2. The salt makes equal passwords look different and defeats precomputed tables.

## The project

Teams of three or four build a small application on top of a PostgreSQL database. Teams are formed in the lab of week 3, and nobody works alone. The topic is free but must need at least six tables and one many-to-many relationship.

There are three deliverables. The proposal, one page with an entity-relationship diagram, is due in week 5. The schema with sample data is due in week 9. The final version with a ten-minute demonstration is due in week 14, in the lab.

Half of the project grade is for the schema and the queries, a quarter for the report, and a quarter for the demonstration. At least three queries must be tuned, with EXPLAIN ANALYZE output from before and after. The look of the user interface is not graded.

Every member hands in a short statement about who did what. If the statements show that somebody did not contribute, that person's grade is lowered and not the team's.
