# Design: the spool transport (`RIFT/ledger/spool.py`)

Scope: how pilots on a shared filesystem divide one ledger run, as implemented at RIFT `bacbf4ad` with the review fixes of `ee9fc011` and `4003a243`. The run itself is in `DESIGN_ledger_run.md`.

`rift-run --transport spool` makes the process one pilot. A run is N such commands, one
per scheduler job, on one run directory that all their hosts share. There is no
controller process. `spool.run` loops; each pass:

1. If `HEAD.json` says the run is over, stop the engines and exit with the run's status.
2. While a slot is free, `Spool.claim` an open ticket and start an engine on it.
3. If a slot is still free, `Spool.tick`: take the tick lock, close dead leases, settle
   new records, run `controller.tick`, write tickets, release the lock.
4. If nothing happened, sleep `--poll`.

The first start is serialized by `start.lock` (`spool.start_lock`), so N pilots that
start together create the run once.

## Layout, under the run directory

| Path | Written by | Content |
|---|---|---|
| `spool/open/<lease>.json` | ticker | the lease dict plus `base`, by `write_atomic` |
| `spool/claimed/<lease>.<pilot>.json` | claiming pilot | the same ticket, by rename |
| `spool/done/<lease>.json` | pilot, or ticker for a lost pilot | `lease_record`: status, rows, rows missing, key in flight, `killed` (stopped), NoLoop-off lines |
| `spool/pilots/<pilot>.json` | pilot | card: host, slots, pid, held leases, `beat` counter |
| `ctl/tick.lock.<n>`, `start.lock.<n>` | exclusive create | turn n of a lock: its holder's pilot id |
| `<lock>.<n>.beat`, `<lock>.<n>.free` | the holder of turn n | it lives; it is done |
| `ctl/pilots/<pilot>.jsonl` | pilot | start, claim, engine ended, lock broken, lock lost, lease unread, io error, no more leases, exit |
| `ctl/supervisor_state.json` | ticker | launches, strikes, settled leases, deferred keys (`defer`), `lost_on` |

The lease, shard, in-flight and log files are as in the one-host transport.

## Claim, rows and records

`Spool.claim` renames a ticket from `open/` to `claimed/<lease>.<pilot>.json`. One
rename wins. On an error it checks whether the new name exists, which only this
pilot could have made. The engine appends one JSON line per row to its shard and calls
`fsync` after each (`engine.Engine.write`); the in-flight file is synced the same way.
Every other file is written by `controller.write_atomic` (temporary name, `fsync`,
rename) or `spool.create_exclusive` (temporary name, `fsync`, hard link, remove the
temporary), so a name never shows without its content. A directory is never synced.
The tick creates a lease file with `O_EXCL`.

A ticket can be claimed between the tick's listing and its read. The read of the old name
then fails, and the tick looks for the ticket under `claimed/`. Found there, its rows count
as busy and its lease as running, so they get no second lease and the version stays open
until the lease's record is read. A tick that cannot read a ticket, or the keys of
a lease that is open or claimed, ends there and publishes nothing more. The pilot ticks again
at its next pass (`Spool.owed`) and logs `lease unread` once per lease. An open ticket of a version that has just closed can still be claimed before the
tick removes it. That lease repeats rows, which the ledger counts as `repeats` and does
not use.

## Lost pilots

A pilot writes its card again every `stale_after`/6 seconds (`Spool.beat`) with a
higher counter, naming the leases its engines hold. `Spool.idle` gives, for each claimed
lease with no record, how long this pilot's own monotonic clock has seen the claimer's
counter stand still. No file time and no other host's clock is read. Past `--stale-after`
the ticker writes a `done/` record for the lease with `stale=True` and `killed=True`
(`Spool.tick`). A pilot starts with nothing watched, so it closes nothing in its first
`--stale-after` seconds. The rows already in the shard stay.

A closed lease is evidence of nothing. It carries the key in flight and the host. The key
goes last in its next lease, earns no strike, and `lost_on` in the state file names the
host. A pilot whose lease another pilot closed sees the record and kills its own engine
(`finish(slot, True)`). A late record is ignored by `create_exclusive`. A SIGTERM to a
pilot, or to its engine, is recorded as stopped. Engines run under `LEASH`, which kills
the engine's process group when the pilot's end of a pipe closes. `--engine-idle` kills an
engine whose shard, in-flight file and log stand still, and judges it as an engine death.

## A pilot whose engine does not work

A pilot with `BARREN_LIMIT` (3) barren leases in a row takes no more leases and writes
`slots: 0` on its card, so the others cut no lease for it. A barren lease ends with rows
missing and no evidence against one point. While `Spool.live_slots` shows another pilot,
it waits and exits with the run's status. Alone it exits 6. Under
`--ledger-run-pilots N` each pilot is one DAG node, so a run that certifies does not fail
the node of a pilot on a bad device, and that pilot holds its slot until the run ends
rather than leaving it to a retry of the same node.

## The lock

A lock is taken in numbered turns; there is no `flock`. Turn n is the file `<lock>.<n>`, made by
an exclusive create, and the pilot that made the highest turn holds the lock. Rules:

1. A pilot lists the turns and makes the next one, if the highest is marked free or its holder has
   shown no sign of life for `LOCK_STALE` (120 s, fixed).
2. A holder shows life every 20 s from a thread (`Lock.renew`), so a long fit keeps the lock. It
   writes a new `.beat` file each time: other clients see a time of creation and not one set with
   `utime`. The age is the difference to the time of a new probe file.
3. A holder marks its turn free when it is done, and removes the turns below its own when it starts.
4. Nobody replaces or removes the highest turn.

By rule 4 a pilot that stands still at any step, for any time, cannot undo a later turn. When it
goes on it makes a turn that exists, which fails, or one below the highest, which holds nothing.
File times decide when a pilot takes over and never who holds. A wrong time costs a tick.

Every file a tick publishes goes through `Lock.fence`: the state, proposals, plans, HEAD,
tables, the certificate, leases and tickets. `controller.write_atomic` calls the fence with
the content on disk, just before the rename. A holder whose lock was broken raises
`LockLost` there, writes nothing more, and ticks again later. The fence lists the turns, after
making a probe file so that the client does not list from its cache. The first start of a run is
fenced in the same way: a pilot that stood still joins the run another made. Lease files with no ticket
are ignored, and the next tick leases their rows again. The tick settles each record once
and counts NoLoop-off lines over all records before it writes anything else
(`_stop_off_noloop`). For a lease closed as stale it reads the log again, since the engine may
have written after the close.

A pilot that finds such lines itself, in an old log at its start or in the log of its own engine,
leaves only through `Spool.stop_off`. That takes the lock, sets `HEAD.json` to FAILED and
returns 5, also when the run is DONE: a finished run has no later tick to do it. Other pilots may
have left with 0 by then. `verify` then exits 1 for the certificate.

`HEAD.json` and the state file are found by listing the directory (`listed_json`); a file that
is listed and unreadable ends the tick.

## Run directory requirements

The run directory must be on a filesystem that all pilot hosts see and that supports
hard links. `create_exclusive` exits with a message on EPERM, ENOSYS, ENOTSUP or
EOPNOTSUPP. It must agree on absolute paths, since the run records them (`cwd` in
`engine.json`). The directory listing must be current across hosts; a lookup of a new
name need not be.

## `rift-run` options

| Option | Default | Meaning |
|---|---|---|
| `--transport spool` | `inproc` | this process is one pilot |
| `--fleet N` | 1 | engine slots expected over all pilots; a version is cut into at least N leases |
| `--stale-after S` | 180 | seconds a card's counter may stand still before its lease is closed |
| `--min-lease-rows` | 32 | no lease is smaller |
| `--poll S` | 2 | idle sleep |
| `--engines`, `--engine-gpus` | 1 | slots per pilot; `CUDA_VISIBLE_DEVICES` per slot |
| `--budget S` | none | stop this pilot's engines 30 s before the end; exit 3 |
| `--engine-idle S` | 3600 | hung-engine limit, 0 for none |
| `--chaos` | | refused with spool |

Exit statuses are those of the one-host transport. Every pilot exits with the run's status,
except a barren pilot alone (6) and a pilot whose budget ended or that was stopped (3).
A pilot that cannot start an engine exits 1 with the error.

## Known limits

- Lease count follows `max(fleet, live slots minus running leases, 1)`. Pilots that join
  after a version is cut wait for the next tick's tickets.
- The fleet is fixed at submit time; nothing starts pilots.
- A pilot stalled for `--stale-after` seconds, without dying, loses its lease. Its late
  rows repeat keys; the first row of a key wins.
- OSPool: a lease handed to a pilot whose budget ends before it fetches the lease waits
  `--stale-after` seconds, then its points are leased again. No row is lost.
- A pilot that is lost for good after its lease was closed reports nothing. Lines its engine
  writes after the last tick are found only by a pilot that starts on the run later.
- Late rows of a lease closed as stale repeat keys under a shard name that may sort first. After
  the certificate they can make `verify` report a difference; the certificate stands.
- On CephFS a file's time comes from the client that wrote it. Hosts whose clocks differ by more
  than 120 s take the lock from each other, and ticks are repeated.
- The instant between the fence's read and the rename is open: a filesystem has no
  compare-and-rename. A holder that stops there for 120 s can still publish one file.
- Directories are not synced, so a host crash can lose a rename or a link. The tick finds
  the loss as a lease with no record.
- Each lease starts one ILE process, about 18 s on a quiet node.
- A barren pilot holds its scheduler slot idle until the run ends.
- A pilot that cannot read its run directory for 10 passes in a row exits with the error.
- No site that lacks a shared filesystem.
