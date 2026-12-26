# Lecture 10: Logging and Recovery

Memory is lost when the power fails. The database must bring back every committed change and remove every trace of the unfinished ones.

## Write-ahead logging

Before a changed page may be written to disk, the log record describing the change must be there first. That rule gives write-ahead logging its name. A commit is confirmed to the client as soon as the log up to the commit record is on disk; the pages themselves can follow later. Appending to one log file is much faster than writing pages scattered all over the disk, so this is not only safer but also quicker.

Group commit waits a moment and flushes the log records of many transactions with a single disk write.

## Checkpoints

A checkpoint writes the dirty pages to disk and notes in the log that everything before a certain point is safe. After a crash the recovery starts from there and not from the beginning of time. Frequent checkpoints make recovery short but cause more writing during normal work.

## Restart after a crash

The ARIES method has three passes. Analysis reads the log from the last checkpoint and finds out which transactions were running and which pages were dirty. Redo repeats history: it applies every logged change again, even those of transactions that will lose, until the database looks as it did at the moment of the crash. Undo then rolls back the transactions that had not committed, starting with the most recent change. Each page carries the number of the last log record applied to it, so that redo does not do the same thing twice.

## Backups

A logical backup is a file of SQL statements. It is portable between versions but slow to restore. A physical backup copies the data files. Together with the archived log it allows point-in-time recovery: restore the copy, replay the log, and stop a minute before somebody dropped the wrong table.

Replication is not a backup, because a mistaken DELETE is copied to the replica within milliseconds. And a backup that has never been restored is only a hope. Practice the restore, and write down how long it takes.
