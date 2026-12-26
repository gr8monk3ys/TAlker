# Lecture 5: Storage and the Buffer Pool

## Pages

A database does not read single rows from disk. It reads and writes fixed-size blocks called pages, 8 kilobytes each in PostgreSQL. The number of pages touched, not the number of rows, is the first estimate of what a query costs.

A heap file is a pile of pages in no particular order. Inside a page, a small directory at the start holds the position of each row, and the rows themselves fill the page from the end. A row can then move within its page without changing its address, which is the page number plus the slot in the directory.

## Rows that do not fit

A long text or image is not kept in the row. PostgreSQL compresses it and, if it is still large, cuts it into chunks in a side table, leaving a pointer behind. Queries that do not ask for the column never pay for it.

## The buffer pool

The buffer pool is the area of memory in which the database keeps copies of pages. A request for a page that is already there needs no disk access. A page that was changed in memory but not yet written back is called dirty.

When the pool is full, some page has to leave. Least recently used is the obvious policy, but one big table scan would then push out everything useful. This is called sequential flooding. Real systems therefore use approximations such as the clock algorithm, and give large scans a small ring of pages of their own.

## Why not let the operating system do it

The operating system also caches files, but it does not know which pages a query needs next, and it might write a changed page to disk too early, before the log record that describes the change. A DBMS must control the order of its writes, or it could not recover from a crash.

## Row stores and column stores

A row store keeps all the columns of a row together, which suits applications that read and change whole records. A column store keeps each column in its own file. A report that adds up one column out of fifty then reads only a fiftieth of the data, and similar values next to each other compress well. The price is that inserting one record touches many files.
