# Roadmap

Written 2026-11-30. Sources: [notes/subvert.md](notes/subvert.md) (what
the first customer integration hit), [notes/gaps.md](notes/gaps.md)
(what bog cannot express yet), [notes/factorized.md](notes/factorized.md)
(state and delta savings in joins). Ordering rule: things a real user
measured or tripped over come before things we think would be nice.

Sizes: S is a day or less, M is a few days, L is a week or more. They
are guesses from reading the code; nothing here has been prototyped.

## Now: unblock subvert

The customer is running with a 64 GiB memtable and an 8 GiB memory
budget to get around the first and third items. Those workarounds are
the measure of done: they should be able to delete both.

- [ ] **Block cache hit path** (M). Replace the store-wide mutex and
      `BTreeMap` reorder on every hit (`BlockCache::get_or_load`,
      `src/store/table.rs`) with CLOCK or SIEVE, so a hit writes one
      atomic. Their sharding experiment went from 17.7 to 67.9 req/s at
      16 workers; this should do at least as well.
- [ ] **Read counters** (S). Cache hits, misses and evictions, and
      blocks read per table, on the stats struct. Lands with the item
      above so its effect is measured by us and not by a stack sampler.
- [ ] **Byte-sized rebuild chunks** (S). `REBUILD_CHUNK` counts rows
      (`src/database.rs`); commit on the transaction's byte gauge
      instead, so a rebuild fits the default budget whatever the fan-out.
- [x] **Small API holes, one pass** (S each; `tests/groups.rs`):
  - [x] `GroupRead::count(&key)` from the existing `totals` tally
        (scans where the view keeps none: `distinct`, `reduce`).
  - [x] `concat` on `Keyed<K, V>`.
  - [x] A values-only group iterator: `members` / `members_rev`.
  - [x] `min_by_key` / `max_by_key` / `top_by` on groups.
- [ ] **Drop unregistered base tables on open**, behind an explicit
      builder option (S). Views already do this.
- [ ] **Docs** (S-M): the operator reference page with recipes (left
      join, top-k, counts); notes on identical upserts, `checkpoint()`,
      `block_in_place`, prefix matching in search.
- [ ] Ask subvert for the sharded-cache diff and a rerun of
      `examples/load.rs` after the cache change.

## Next: sync, read cost and join ergonomics

Sync is wanted soon, so resumable subscriptions lead this tier. That
is the whole of the sync work for now; partial replication waits.

- [ ] **Resume a subscription after restart** (M-L). A retained log of
      encoded change sets keyed by epoch and `subscribe_from(epoch)`,
      with a retention rule for the log (`Retain` already has the
      shapes). Everything else in sync builds on it.
- [ ] **`lookup`, the key-preserving foreign-key join** (M-L).
      factorized.md item 2. Subvert wrote three tagged-union enums and
      reducers to get left and multi-way joins; this replaces them and
      stops storing widened rows. Depends on:
  - [ ] **Computed state for `Join`** (M). factorized.md item 1.
- [ ] **Bloom filters per table** (M). Most of subvert's point reads
      are misses. Format change.
- [ ] **Restart points within blocks** (M). `Table::get` scans a block
      linearly. Same format bump as the filters; do them together.
      Breaking the format is fine and no upgrade path is needed: the
      aim is to reach a stable format soon, so batch every known format
      change here (including the doubled `Vec<u8>` key encoding in
      `src/store/codec.rs`) rather than spread them out.
- [ ] **Per-keyspace accounting** (S-M). Entries and bytes per
      keyspace on `MemoryStats`, so "which view is the 1.7 GB" has an
      answer. Partly settles the accounting TODO on `OpDag`
      (`src/dataflow/graph.rs`).
- [ ] **Read-only open** (M). A second process can inspect a live
      store without copying it.

## Then: time and rebuilds

- [ ] **Wall-clock time** (M). A clock `Cell` written by a ticker,
      plus an operator that walks an expiry-ordered index as it
      advances. Covers TTLs, due jobs and sliding windows, and answers
      the "ops that always need to run" question in `OpDag::run`: they
      run because the clock is an input.
- [ ] **Per-view rebuild** (L). One fingerprint per view and its
      upstream instead of one for the graph. 70 s at subvert's size
      today; becomes pressing at roughly ten times that.

## Later, in no fixed order

- [ ] Roaring-bitmap `Merge` type, if subvert's search direction holds.
- [ ] A "keep everything decoded" store option, replacing the
      memtable-limit trick for read-mostly stores that fit in memory.
- [ ] Partial replication (after resumable subscriptions).
- [ ] A `hold` operator: pass input through only when the clock
      crosses a boundary, for dataflow that should recompute on a
      schedule (the daily recommendation case). Deferred; needs
      wall-clock time first.
- [ ] Rank and count-in-range on ordered views.
- [ ] Row history and as-of reads.
- [ ] `join_count` / `join_sum` (factorized.md item 3).
- [ ] Geospatial key codec and range cover.
- [ ] Further `Merge` impls (max-register, last-writer-wins), once the
      trait's laws are written down.
- [ ] Housekeeping: the `RunIndex` TODO in `src/store/merge.rs` and the
      `In`/`Out` redundancy in `src/dataflow/node.rs`.

## Not planned

Dictionary encoding in the store, a query algebra, mmap, projection on
read, recursion, phrase and fuzzy search, vector search, runtime-defined
views. Reasons are in subvert.md and gaps.md.
