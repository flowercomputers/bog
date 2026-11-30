//! Sorted tables: the on-disk form of a checkpoint.
//!
//! A table holds sorted runs for any number of keyspaces. Keys are stored in
//! their [`OrderedCodec`](crate::store::codec::OrderedCodec) encoding, whose byte
//! order matches the key type's `Ord`, so the table compares raw bytes and
//! never needs to know key or value types.
//!
//! ```text
//! magic "bogsst", format version u16
//! data block*      entries, restart offsets, then crc32 of both
//! index frame*     a run index's encoding, then crc32 of it
//! index            per keyspace: the offset, length and first key of each
//!                  block; then, optionally, the keyspace, name, offset and
//!                  length of each index frame
//! footer           index offset u64 | index len u64 | epoch u64 | index crc32 | magic
//! ```
//!
//! An entry is `shared | unshared | value | key suffix | value bytes`, the
//! first three being varints. A key is stored as the bytes it does not
//! share with the key before it: `shared` counts the bytes it does,
//! `unshared` the bytes that follow. `value` is the length of the encoded
//! value shifted left one bit, or `1` for a tombstone, which has no bytes.
//!
//! Every [`RESTART_EVERY`]th entry of a block is a restart: it shares
//! nothing, so its key is whole. A block ends with the offset of each
//! restart and their count, as `u32`s, so a point read finds its restart
//! by binary search and walks at most `RESTART_EVERY` entries from it.
//! Fixed-width integers are little endian.
//!
//! Opening a table reads only its footer and index. Data blocks are read on
//! demand, through a [`BlockCache`] shared by every table in the store for
//! reads, or straight from disk for compaction. Their checksums are
//! verified whenever they are read from disk.

use std::{
    collections::VecDeque,
    fs::{File, OpenOptions},
    hash::BuildHasher,
    io::{BufWriter, Write},
    ops::Range,
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed},
    },
};

use smallvec::SmallVec;

use crate::hash::{Fixed, Map};
use crate::{
    error::{Error, IoContext, Result},
    store::{index::TableIndexes, manifest::FORMAT, options::ReadStats},
};

/// Opens and closes a table: a name and the [format](FORMAT) version.
const MAGIC: &[u8; 8] = &[
    b'b',
    b'o',
    b'g',
    b's',
    b's',
    b't',
    FORMAT as u8,
    (FORMAT >> 8) as u8,
];
const FOOTER: usize = 8 + 8 + 8 + 4 + 8;
/// The default block size: a block is cut once its entries reach this.
pub(crate) const DEFAULT_BLOCK_SIZE: usize = 4096;
/// Entries between restarts: the most a point read walks in a block.
const RESTART_EVERY: usize = 16;

fn put_varint(out: &mut Vec<u8>, mut n: u64) {
    while n >= 0x80 {
        out.push(n as u8 | 0x80);
        n >>= 7;
    }
    out.push(n as u8);
}

/// The varint at `*at` in `b[..end]`, moving `at` past it.
#[inline]
fn take_varint(b: &[u8], end: usize, at: &mut usize) -> Option<u64> {
    let mut n = 0u64;
    let mut shift = 0;
    loop {
        if *at >= end || shift > 63 {
            return None;
        }
        let byte = b[*at];
        *at += 1;
        n |= ((byte & 0x7f) as u64) << shift;
        if byte < 0x80 {
            return Some(n);
        }
        shift += 7;
    }
}

fn shared_prefix(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

struct BlockHandle {
    offset: u64,
    /// Including the trailing crc.
    len: u32,
    first_key: Box<[u8]>,
}

/// Writes a table. Keyspaces must be begun in ascending id order and keys
/// pushed in ascending encoded order within each.
pub(crate) struct TableBuilder {
    path: PathBuf,
    out: BufWriter<File>,
    block_size: usize,
    offset: u64,
    index: Vec<(u64, Vec<BlockHandle>)>,
    frames: Vec<(u64, String, u64, u32)>,
    block: Vec<u8>,
    block_first: Option<Vec<u8>>,
    /// Where each restart of the open block begins.
    restarts: Vec<u32>,
    /// Entries since the last restart.
    since_restart: usize,
    /// The key last pushed to the open block.
    last_key: Vec<u8>,
}

impl TableBuilder {
    /// Create a new table file; fails if it already exists. Blocks are cut
    /// once their entries reach `block_size` bytes.
    pub fn create(path: &Path, block_size: usize) -> Result<Self> {
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .ctx("creating table", path)?;
        let mut out = BufWriter::new(file);
        out.write_all(MAGIC).ctx("writing table", path)?;
        Ok(TableBuilder {
            path: path.to_path_buf(),
            out,
            block_size,
            offset: MAGIC.len() as u64,
            index: Vec::new(),
            frames: Vec::new(),
            block: Vec::with_capacity(block_size * 2),
            block_first: None,
            restarts: Vec::new(),
            since_restart: 0,
            last_key: Vec::new(),
        })
    }

    pub fn begin_keyspace(&mut self, ks: u64) -> Result<()> {
        self.cut_block()?;
        if let Some((prev, _)) = self.index.last() {
            assert!(*prev < ks, "keyspaces out of order");
        }
        self.index.push((ks, Vec::new()));
        Ok(())
    }

    /// Add a row: its encoded key and value, or `None` for a tombstone.
    pub fn push(&mut self, key: &[u8], value: Option<&[u8]>) -> Result<()> {
        assert!(!self.index.is_empty(), "push before begin_keyspace");
        if self.block_first.is_none() {
            self.block_first = Some(key.to_vec());
        }
        let shared = if self.restarts.is_empty() || self.since_restart == RESTART_EVERY {
            self.restarts.push(self.block.len() as u32);
            self.since_restart = 0;
            0
        } else {
            shared_prefix(&self.last_key, key)
        };
        self.since_restart += 1;
        put_varint(&mut self.block, shared as u64);
        put_varint(&mut self.block, (key.len() - shared) as u64);
        put_varint(&mut self.block, value.map_or(1, |v| (v.len() as u64) << 1));
        self.block.extend_from_slice(&key[shared..]);
        if let Some(value) = value {
            self.block.extend_from_slice(value);
        }
        self.last_key.clear();
        self.last_key.extend_from_slice(key);
        if self.block.len() >= self.block_size {
            self.cut_block()?;
        }
        Ok(())
    }

    /// Keep `frame`, the encoding of run index `name` over keyspace `ks`,
    /// in the table.
    pub fn index_frame(&mut self, ks: u64, name: &str, frame: &[u8]) -> Result<()> {
        self.cut_block()?;
        self.out.write_all(frame).ctx("writing table", &self.path)?;
        self.out
            .write_all(&crc32fast::hash(frame).to_le_bytes())
            .ctx("writing table", &self.path)?;
        let len = frame.len() as u32 + 4;
        self.frames.push((ks, name.to_string(), self.offset, len));
        self.offset += len as u64;
        Ok(())
    }

    fn cut_block(&mut self) -> Result<()> {
        let Some(first_key) = self.block_first.take() else {
            return Ok(());
        };
        for at in &self.restarts {
            self.block.extend(at.to_le_bytes());
        }
        self.block
            .extend((self.restarts.len() as u32).to_le_bytes());
        self.restarts.clear();
        self.since_restart = 0;
        self.block
            .extend(crc32fast::hash(&self.block).to_le_bytes());
        self.out
            .write_all(&self.block)
            .ctx("writing table", &self.path)?;
        let len = self.block.len() as u32;
        self.index
            .last_mut()
            .expect("a block belongs to a keyspace")
            .1
            .push(BlockHandle {
                offset: self.offset,
                len,
                first_key: first_key.into(),
            });
        self.offset += len as u64;
        self.block.clear();
        Ok(())
    }

    /// Write the index and footer, then fsync. `epoch` is the newest epoch
    /// the table covers.
    pub fn finish(mut self, epoch: u64) -> Result<()> {
        self.cut_block()?;
        let mut index = Vec::new();
        let keyspaces: Vec<_> = self.index.iter().filter(|(_, b)| !b.is_empty()).collect();
        index.extend((keyspaces.len() as u32).to_le_bytes());
        for (ks, blocks) in keyspaces {
            index.extend(ks.to_le_bytes());
            index.extend((blocks.len() as u32).to_le_bytes());
            for b in blocks {
                index.extend(b.offset.to_le_bytes());
                index.extend(b.len.to_le_bytes());
                index.extend((b.first_key.len() as u32).to_le_bytes());
                index.extend(&b.first_key);
            }
        }
        if !self.frames.is_empty() {
            index.extend((self.frames.len() as u32).to_le_bytes());
            for (ks, name, offset, len) in &self.frames {
                index.extend(ks.to_le_bytes());
                index.extend((name.len() as u32).to_le_bytes());
                index.extend(name.as_bytes());
                index.extend(offset.to_le_bytes());
                index.extend(len.to_le_bytes());
            }
        }
        let mut footer = Vec::with_capacity(FOOTER);
        footer.extend(self.offset.to_le_bytes());
        footer.extend((index.len() as u64).to_le_bytes());
        footer.extend(epoch.to_le_bytes());
        footer.extend(crc32fast::hash(&index).to_le_bytes());
        footer.extend(MAGIC);

        let path = self.path;
        self.out.write_all(&index).ctx("writing table", &path)?;
        self.out.write_all(&footer).ctx("writing table", &path)?;
        let file = self
            .out
            .into_inner()
            .map_err(|e| e.into_error())
            .ctx("writing table", &path)?;
        file.sync_all().ctx("syncing table", &path)
    }
}

/// An open table: its index in memory, its blocks on disk.
pub(crate) struct Table {
    /// Unique within the store; names this table's blocks in the cache.
    number: u64,
    path: PathBuf,
    file: File,
    /// Bytes on disk.
    size: u64,
    epoch: u64,
    index: Map<u64, Vec<BlockHandle>>,
    /// Run index frames: (keyspace, name) to offset and length with crc.
    frames: Map<(u64, String), (u64, u32)>,
    /// Run indexes loaded so far.
    indexes: TableIndexes,
}

/// A little-endian cursor over the index bytes.
struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Option<&[u8]> {
        let end = self.at.checked_add(n).filter(|&end| end <= self.b.len())?;
        let s = &self.b[self.at..end];
        self.at = end;
        Some(s)
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

/// One entry of a verified block.
struct Entry {
    /// Bytes of the key shared with the entry before.
    shared: usize,
    /// The rest of the key.
    suffix: Range<usize>,
    /// The value, or `None` for a tombstone.
    value: Option<Range<usize>>,
    /// Where the next entry starts.
    next: usize,
}

/// Where a block's entries end and how many restarts follow them. An
/// error is the offset that makes no sense.
fn block_layout(block: &[u8]) -> Result<(usize, usize), usize> {
    let count_at = block.len().checked_sub(4).ok_or(0usize)?;
    let count = u32::from_le_bytes(block[count_at..].try_into().unwrap()) as usize;
    let end = count
        .checked_mul(4)
        .and_then(|bytes| count_at.checked_sub(bytes))
        .ok_or(count_at)?;
    Ok((end, count))
}

/// The entry at `at` in a block whose entries end at `end`, or `None` at
/// the end. An error is the offset that makes no sense.
#[inline]
fn entry_at(block: &[u8], end: usize, at: usize) -> Result<Option<Entry>, usize> {
    if at == end {
        return Ok(None);
    }
    let mut p = at;
    let shared = take_varint(block, end, &mut p).ok_or(at)? as usize;
    let unshared = take_varint(block, end, &mut p).ok_or(at)? as usize;
    let value = take_varint(block, end, &mut p).ok_or(at)?;
    let key_end = p.checked_add(unshared).filter(|&e| e <= end).ok_or(p)?;
    let (value, next) = if value & 1 == 1 {
        (None, key_end)
    } else {
        let value_end = key_end
            .checked_add((value >> 1) as usize)
            .filter(|&e| e <= end)
            .ok_or(key_end)?;
        (Some(key_end..value_end), value_end)
    };
    Ok(Some(Entry {
        shared,
        suffix: p..key_end,
        value,
        next,
    }))
}

/// The offset of the last of a block's `restarts` whose key is at or
/// before `probe`; `None` if the block's first key is past it.
fn restart_before(
    block: &[u8],
    end: usize,
    restarts: usize,
    probe: &[u8],
) -> Result<Option<usize>, usize> {
    let offset = |i: usize| {
        let at = end + 4 * i;
        u32::from_le_bytes(block[at..at + 4].try_into().unwrap()) as usize
    };
    // restarts below `lo` are at or before the probe, those from `hi` past it
    let (mut lo, mut hi) = (0, restarts);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let at = offset(mid);
        let entry = entry_at(block, end, at)?
            .filter(|e| e.shared == 0)
            .ok_or(at)?;
        if &block[entry.suffix] <= probe {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    Ok(lo.checked_sub(1).map(offset))
}

impl Table {
    /// Open a table, reading and checking its footer and index.
    pub fn open(path: &Path, number: u64) -> Result<Table> {
        let corrupt = |offset: u64, why: &str| Error::corrupt(path, offset, why);
        let file = File::open(path).ctx("opening table", path)?;
        let size = file.metadata().ctx("opening table", path)?.len();
        if size < (MAGIC.len() + FOOTER) as u64 {
            return Err(corrupt(0, "too short to be a table"));
        }
        let mut head = [0u8; 8];
        file.read_exact_at(&mut head, 0)
            .ctx("reading table", path)?;
        if head[..6] != MAGIC[..6] {
            return Err(corrupt(0, "not a table"));
        }
        if &head != MAGIC {
            return Err(Error::Format {
                found: u16::from_le_bytes([head[6], head[7]]) as u32,
                supported: FORMAT,
            });
        }

        let footer_at = size - FOOTER as u64;
        let mut footer = [0u8; FOOTER];
        file.read_exact_at(&mut footer, footer_at)
            .ctx("reading table", path)?;
        let field = |at: usize| u64::from_le_bytes(footer[at..at + 8].try_into().unwrap());
        let (index_at, index_len, epoch) = (field(0), field(8), field(16));
        let crc = u32::from_le_bytes(footer[24..28].try_into().unwrap());
        if &footer[28..] != MAGIC {
            return Err(corrupt(footer_at, "bad footer magic"));
        }
        if index_at
            .checked_add(index_len)
            .is_none_or(|end| end != footer_at)
        {
            return Err(corrupt(footer_at, "index does not end at the footer"));
        }

        let mut raw = vec![0u8; index_len as usize];
        file.read_exact_at(&mut raw, index_at)
            .ctx("reading table", path)?;
        if crc32fast::hash(&raw) != crc {
            return Err(corrupt(index_at, "index checksum mismatch"));
        }
        let truncated = || corrupt(index_at, "index truncated");
        let mut r = Reader { b: &raw, at: 0 };
        let mut index = Map::default();
        for _ in 0..r.u32().ok_or_else(truncated)? {
            let ks = r.u64().ok_or_else(truncated)?;
            let n = r.u32().ok_or_else(truncated)?;
            let mut blocks: Vec<BlockHandle> = Vec::with_capacity(n as usize);
            for _ in 0..n {
                let offset = r.u64().ok_or_else(truncated)?;
                let len = r.u32().ok_or_else(truncated)?;
                let key_len = r.u32().ok_or_else(truncated)? as usize;
                let first_key: Box<[u8]> = r.take(key_len).ok_or_else(truncated)?.into();
                if offset
                    .checked_add(len as u64)
                    .is_none_or(|end| end > index_at)
                    || len < 4
                {
                    return Err(corrupt(index_at, "block outside the data region"));
                }
                if blocks.last().is_some_and(|b| b.first_key >= first_key) {
                    return Err(corrupt(index_at, "blocks out of order"));
                }
                blocks.push(BlockHandle {
                    offset,
                    len,
                    first_key,
                });
            }
            index.insert(ks, blocks);
        }
        let mut frames = Map::default();
        if r.at != raw.len() {
            for _ in 0..r.u32().ok_or_else(truncated)? {
                let ks = r.u64().ok_or_else(truncated)?;
                let name_len = r.u32().ok_or_else(truncated)? as usize;
                let name = r.take(name_len).ok_or_else(truncated)?;
                let name = String::from_utf8(name.to_vec())
                    .map_err(|_| corrupt(index_at, "index frame name is not utf-8"))?;
                let offset = r.u64().ok_or_else(truncated)?;
                let len = r.u32().ok_or_else(truncated)?;
                if offset
                    .checked_add(len as u64)
                    .is_none_or(|end| end > index_at)
                    || len < 4
                {
                    return Err(corrupt(index_at, "index frame outside the data region"));
                }
                frames.insert((ks, name), (offset, len));
            }
        }
        if r.at != raw.len() {
            return Err(corrupt(index_at, "trailing bytes in index"));
        }

        Ok(Table {
            number,
            path: path.to_path_buf(),
            file,
            size,
            epoch,
            index,
            frames,
            indexes: TableIndexes::default(),
        })
    }

    /// The run indexes loaded so far.
    pub(crate) fn indexes(&self) -> &TableIndexes {
        &self.indexes
    }

    /// The checked frame of run index `name` over keyspace `ks`, if the
    /// table keeps one.
    pub(crate) fn aux_frame(&self, ks: u64, name: &str) -> Result<Option<Vec<u8>>> {
        let Some(&(offset, len)) = self.frames.get(&(ks, name.to_string())) else {
            return Ok(None);
        };
        let mut buf = vec![0u8; len as usize];
        self.file
            .read_exact_at(&mut buf, offset)
            .ctx("reading table", &self.path)?;
        let (frame, crc) = buf.split_at(buf.len() - 4);
        if crc32fast::hash(frame) != u32::from_le_bytes(crc.try_into().unwrap()) {
            return Err(self.corrupt(offset, "index frame checksum mismatch"));
        }
        buf.truncate(buf.len() - 4);
        Ok(Some(buf))
    }

    pub fn number(&self) -> u64 {
        self.number
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Bytes on disk.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// Estimated bytes the in-memory index holds.
    pub fn index_bytes(&self) -> usize {
        self.index
            .values()
            .flatten()
            .map(|b| size_of::<BlockHandle>() + b.first_key.len())
            .sum()
    }

    /// Data blocks in keyspace `ks`.
    #[cfg(test)]
    pub fn blocks(&self, ks: u64) -> usize {
        self.index.get(&ks).map_or(0, Vec::len)
    }

    pub fn keyspaces(&self) -> impl Iterator<Item = u64> + '_ {
        self.index.keys().copied()
    }

    fn corrupt(&self, offset: u64, why: &str) -> Error {
        Error::corrupt(&self.path, offset, why)
    }

    /// The encoded value stored for `key` in keyspace `ks`, as a block and
    /// the value's byte range within it. `None` if this table does not
    /// mention the key; a tombstone is a hit with no range.
    #[allow(clippy::type_complexity)]
    pub fn get(
        &self,
        ks: u64,
        key: &[u8],
        cache: &BlockCache,
    ) -> Result<Option<(Arc<[u8]>, Option<Range<usize>>)>> {
        let Some(blocks) = self.index.get(&ks) else {
            return Ok(None);
        };
        // the last block starting at or before the key is the only one
        // that can hold it
        let i = blocks.partition_point(|b| &*b.first_key <= key);
        let Some(handle) = i.checked_sub(1).map(|i| &blocks[i]) else {
            return Ok(None);
        };
        let block = self.block(handle, Some(cache))?;
        let bad = |o| self.bad_entry(handle, o);
        let (end, restarts) = block_layout(&block).map_err(bad)?;
        let mut found = None;
        // and in it, the run after the last restart at or before the key
        if let Some(mut at) = restart_before(&block, end, restarts, key).map_err(bad)? {
            let mut cur: SmallVec<[u8; 64]> = SmallVec::new();
            while let Some(e) = entry_at(&block, end, at).map_err(bad)? {
                if e.shared > cur.len() {
                    return Err(bad(at));
                }
                cur.truncate(e.shared);
                cur.extend_from_slice(&block[e.suffix]);
                match cur[..].cmp(key) {
                    std::cmp::Ordering::Less => at = e.next,
                    std::cmp::Ordering::Equal => {
                        found = Some(e.value);
                        break;
                    }
                    std::cmp::Ordering::Greater => break,
                }
            }
        }
        cache.probed(found.is_some());
        Ok(found.map(|v| (block, v)))
    }

    fn bad_entry(&self, handle: &BlockHandle, at: usize) -> Error {
        self.corrupt(handle.offset + at as u64, "entry runs past its block")
    }

    /// A block's entries, from the cache if one is given, else from disk.
    fn block(&self, handle: &BlockHandle, cache: Option<&BlockCache>) -> Result<Arc<[u8]>> {
        let read = || {
            let mut buf = vec![0u8; handle.len as usize];
            self.file
                .read_exact_at(&mut buf, handle.offset)
                .ctx("reading table", &self.path)?;
            let (entries, crc) = buf.split_at(buf.len() - 4);
            if crc32fast::hash(entries) != u32::from_le_bytes(crc.try_into().unwrap()) {
                return Err(self.corrupt(handle.offset, "block checksum mismatch"));
            }
            buf.truncate(buf.len() - 4);
            Ok(buf.into())
        };
        match cache {
            Some(cache) => cache.get_or_load((self.number, handle.offset), read),
            None => read(),
        }
    }

    /// A cursor over keyspace `ks`, before its first entry. With no cache,
    /// blocks are read straight from disk and not kept.
    pub fn cursor<'a>(&'a self, ks: u64, cache: Option<&'a BlockCache>) -> TableCursor<'a> {
        TableCursor {
            table: self,
            blocks: self.index.get(&ks).map_or(&[], |b| &b[..]),
            cache,
            bi: 0,
            block: None,
            end: 0,
            restarts: 0,
            key: Vec::new(),
            cur: None,
            at: 0,
            started: false,
            entries: Vec::new(),
            keys: Vec::new(),
            ei: 0,
        }
    }
}

/// Walks one keyspace of a table in key order, a block at a time, forward
/// or backward.
pub(crate) struct TableCursor<'a> {
    table: &'a Table,
    blocks: &'a [BlockHandle],
    cache: Option<&'a BlockCache>,
    /// The loaded block's index; `blocks.len()` once exhausted.
    bi: usize,
    block: Option<Arc<[u8]>>,
    /// Where the loaded block's entries end, and its restart count.
    end: usize,
    restarts: usize,
    /// The current entry's key, whole.
    key: Vec<u8>,
    /// The current entry: its value's range, `None` for a tombstone, and
    /// the next entry's offset.
    cur: Option<(Option<Range<usize>>, usize)>,
    /// Where the current entry starts, walking forward; past everything
    /// when walking backward, so a forward seek never jumps from there.
    at: usize,
    started: bool,
    /// Walking backward: every entry of the loaded block, as its key's
    /// range in `keys`, its value's range and the next entry's offset;
    /// and the current one's index.
    entries: Vec<(Range<usize>, Option<Range<usize>>, usize)>,
    keys: Vec<u8>,
    ei: usize,
}

impl<'a> TableCursor<'a> {
    pub fn path(&self) -> &'a Path {
        &self.table.path
    }

    /// The current entry's encoded key and value; no value is a tombstone.
    pub fn current(&self) -> Option<(&[u8], Option<&[u8]>)> {
        let (value, _) = self.cur.as_ref()?;
        let block = self.block.as_deref()?;
        Some((&self.key, value.clone().map(|v| &block[v])))
    }

    /// Move to the first entry, if not yet started.
    pub fn start(&mut self) -> Result<()> {
        if !self.started {
            self.started = true;
            self.load(0)?;
        }
        Ok(())
    }

    /// Move to the next entry.
    pub fn advance(&mut self) -> Result<()> {
        self.start()?;
        match self.cur.take() {
            Some((_, next)) => self.read_from(next),
            None => Ok(()),
        }
    }

    /// Move forward to the first entry whose key is at or past `probe`.
    /// Never moves backward.
    pub fn seek(&mut self, probe: &[u8]) -> Result<()> {
        self.start()?;
        if self.current().is_none_or(|(k, _)| k >= probe) {
            return Ok(());
        }
        // the last block starting at or before the probe; later blocks all
        // start past it
        let target = self
            .blocks
            .partition_point(|b| &*b.first_key <= probe)
            .saturating_sub(1)
            .max(self.bi);
        if target != self.bi {
            self.load(target)?;
        }
        // and in it, the last restart at or before the probe, if that is
        // ahead of here
        if self.cur.is_some()
            && let Some(block) = self.block.as_deref()
        {
            let restart = restart_before(block, self.end, self.restarts, probe)
                .map_err(|o| self.table.bad_entry(&self.blocks[self.bi], o))?;
            if let Some(at) = restart.filter(|&at| at > self.at) {
                self.key.clear();
                self.read_from(at)?;
            }
        }
        while self.current().is_some_and(|(k, _)| k < probe) {
            self.advance()?;
        }
        Ok(())
    }

    /// Move to the last entry, if not yet started, to walk backward.
    pub fn start_back(&mut self) -> Result<()> {
        if !self.started {
            self.started = true;
            self.load_back(self.blocks.len().checked_sub(1))?;
        }
        Ok(())
    }

    /// Move to the previous entry.
    pub fn retreat(&mut self) -> Result<()> {
        self.start_back()?;
        if self.cur.is_none() {
            return Ok(());
        }
        if self.ei > 0 {
            self.set_back(self.ei - 1);
            Ok(())
        } else {
            self.load_back(self.bi.checked_sub(1))
        }
    }

    /// Move backward to the last entry whose key is at or before `probe`.
    /// Never moves forward.
    pub fn seek_back(&mut self, probe: &[u8]) -> Result<()> {
        self.start_back()?;
        if self.current().is_none_or(|(k, _)| k <= probe) {
            return Ok(());
        }
        // the last block starting at or before the probe holds the entry,
        // or, if all of it is past the probe, the block before does
        let Some(target) = self
            .blocks
            .partition_point(|b| &*b.first_key <= probe)
            .checked_sub(1)
        else {
            self.cur = None;
            return Ok(());
        };
        if target < self.bi {
            self.load_back(Some(target))?;
        }
        while self.current().is_some_and(|(k, _)| k > probe) {
            self.retreat()?;
        }
        Ok(())
    }

    /// Make entry `ei` of the block loaded for walking backward current.
    fn set_back(&mut self, ei: usize) {
        let (key, value, next) = self.entries[ei].clone();
        self.ei = ei;
        self.key.clear();
        self.key.extend_from_slice(&self.keys[key]);
        self.cur = Some((value, next));
        self.at = usize::MAX;
    }

    /// Read block `bi`: its bytes and where its entries end.
    fn open_block(&mut self, bi: usize) -> Result<()> {
        let handle = &self.blocks[bi];
        let block = self.table.block(handle, self.cache)?;
        let (end, restarts) = block_layout(&block).map_err(|o| self.table.bad_entry(handle, o))?;
        self.block = Some(block);
        self.end = end;
        self.restarts = restarts;
        Ok(())
    }

    /// Load block `bi` and position at its last entry, moving to earlier
    /// blocks if it is empty; with `None`, there is nothing before.
    fn load_back(&mut self, mut bi: Option<usize>) -> Result<()> {
        self.cur = None;
        self.block = None;
        while let Some(i) = bi {
            self.bi = i;
            self.open_block(i)?;
            let block = self.block.as_deref().expect("just opened");
            // keys build on the ones before them, so the block is read
            // from its start and every key kept
            self.entries.clear();
            self.keys.clear();
            self.key.clear();
            let mut at = 0;
            while let Some(e) = entry_at(block, self.end, at)
                .ok()
                .filter(|e| e.as_ref().is_none_or(|e| e.shared <= self.key.len()))
                .ok_or_else(|| self.table.bad_entry(&self.blocks[i], at))?
            {
                self.key.truncate(e.shared);
                self.key.extend_from_slice(&block[e.suffix]);
                let start = self.keys.len();
                self.keys.extend_from_slice(&self.key);
                self.entries.push((start..self.keys.len(), e.value, e.next));
                at = e.next;
            }
            if let Some(last) = self.entries.len().checked_sub(1) {
                self.set_back(last);
                return Ok(());
            }
            bi = i.checked_sub(1);
        }
        Ok(())
    }

    /// Load block `bi` and position at its first entry, skipping to later
    /// blocks if it is empty.
    fn load(&mut self, bi: usize) -> Result<()> {
        self.bi = bi;
        self.cur = None;
        self.block = None;
        if bi < self.blocks.len() {
            self.open_block(bi)?;
            self.key.clear();
            self.read_from(0)?;
        }
        Ok(())
    }

    /// Read the entry at `at` in the loaded block, or move to the next
    /// block. The key held must be that of the entry before, or empty at
    /// a restart.
    fn read_from(&mut self, at: usize) -> Result<()> {
        let Some(block) = self.block.as_deref() else {
            return Ok(());
        };
        match entry_at(block, self.end, at) {
            Ok(Some(e)) if e.shared <= self.key.len() => {
                self.key.truncate(e.shared);
                self.key.extend_from_slice(&block[e.suffix]);
                self.cur = Some((e.value, e.next));
                self.at = at;
                Ok(())
            }
            Ok(None) => self.load(self.bi + 1),
            Ok(Some(_)) => Err(self.table.bad_entry(&self.blocks[self.bi], at)),
            Err(o) => Err(self.table.bad_entry(&self.blocks[self.bi], o)),
        }
    }
}

/// Verified data blocks shared across every table in a store, bounded by
/// total bytes.
///
/// The blocks are in one lock-free map, so a hit takes no lock and
/// writes nothing another reader's hit reads, but the block's own
/// reference count and, the first time, its flag. Eviction is CLOCK,
/// kept apart from the map: blocks wait in arrival order, and one
/// reaching the front is dropped unless it was read since it arrived or
/// was last spared. A block read once, as a scan reads it, therefore
/// leaves before one that point reads keep returning to. The line is
/// split over shards by key, each with an equal part of the budget and
/// a lock that only misses take.
///
/// A block dropped from the map is freed once no reader can still be
/// looking at it, which may be a little after it stops being counted.
pub(crate) struct BlockCache {
    /// (table number, block offset) -> block
    blocks: papaya::HashMap<(u64, u64), Cached, Fixed>,
    shards: Box<[Shard]>,
    /// What each shard may hold, in bytes.
    shard_capacity: usize,
    counters: Box<[Counters]>,
}

/// A shard is not made smaller than this, so that a small cache keeps
/// its whole budget in one place and a large block does not fill a
/// shard by itself.
const MIN_SHARD_BYTES: usize = 4 << 20;
const MAX_SHARDS: usize = 64;

struct Cached {
    block: Arc<[u8]>,
    /// Read since it arrived or was last spared.
    used: AtomicBool,
}

/// Aligned so one shard's lock shares no cache line with the next's.
#[repr(align(128))]
#[derive(Default)]
struct Shard(Mutex<Clock>);

/// The blocks of one shard: exactly those of its keys in the map.
#[derive(Default)]
struct Clock {
    used: usize,
    /// In arrival order, those spared moved to the back.
    line: VecDeque<(u64, u64)>,
}

/// One thread's counts, or a few threads': each thread adds to the set
/// it was dealt, so that counting a hit does not make readers share a
/// cache line.
#[repr(align(128))]
#[derive(Default)]
struct Counters {
    hits: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
    probes: AtomicU64,
    probe_misses: AtomicU64,
}

const COUNTER_SETS: usize = 64;

/// The counter set this thread adds to.
fn counter_set() -> usize {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    thread_local! {
        static SET: usize = NEXT.fetch_add(1, Relaxed) % COUNTER_SETS;
    }
    SET.with(|s| *s)
}

impl BlockCache {
    pub fn new(capacity: usize) -> Self {
        let shards = (capacity / MIN_SHARD_BYTES).clamp(1, MAX_SHARDS);
        // a power of two, so a shard is picked by the hash's top bits
        let shards = 1 << shards.ilog2();
        BlockCache {
            blocks: papaya::HashMap::with_hasher(Fixed),
            shards: (0..shards).map(|_| Shard::default()).collect(),
            shard_capacity: capacity / shards,
            counters: (0..COUNTER_SETS).map(|_| Counters::default()).collect(),
        }
    }

    fn shard(&self, key: (u64, u64)) -> MutexGuard<'_, Clock> {
        let bits = self.shards.len().trailing_zeros();
        // the shift is at least 58, since there are at most 64 shards
        let i = match bits {
            0 => 0,
            _ => Fixed.hash_one(key) >> (64 - bits),
        };
        // a shard is consistent between statements; a panic elsewhere
        // while holding its lock leaves nothing half-done
        let shard = &self.shards[i as usize];
        shard.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn counters(&self) -> &Counters {
        &self.counters[counter_set()]
    }

    fn get_or_load(
        &self,
        key: (u64, u64),
        load: impl FnOnce() -> Result<Arc<[u8]>>,
    ) -> Result<Arc<[u8]>> {
        let blocks = self.blocks.pin();
        if let Some(cached) = blocks.get(&key) {
            // write only on the first read of a block, so a hot block's
            // flag stays shared between cores
            if !cached.used.load(Relaxed) {
                cached.used.store(true, Relaxed);
            }
            self.counters().hits.fetch_add(1, Relaxed);
            return Ok(cached.block.clone());
        }

        // read with no lock held; a racing reader may load the same
        // block, and the later insert simply replaces the earlier one
        let block = load()?;
        self.counters().misses.fetch_add(1, Relaxed);

        // every change to the map is made under its key's shard, so the
        // shard's line and total stay in step with it
        let mut shard = self.shard(key);
        let shard = &mut *shard;
        let cached = Cached {
            block: block.clone(),
            used: AtomicBool::new(false),
        };
        shard.used += block.len();
        match blocks.insert(key, cached) {
            // it keeps the place in line the earlier insert took
            Some(old) => shard.used -= old.block.len(),
            None => shard.line.push_back(key),
        }
        let mut evicted = 0;
        while shard.used > self.shard_capacity {
            let Some(front) = shard.line.pop_front() else {
                break;
            };
            let cached = blocks.get(&front).expect("the line names cached blocks");
            if cached.used.swap(false, Relaxed) {
                shard.line.push_back(front);
            } else {
                shard.used -= cached.block.len();
                blocks.remove(&front);
                evicted += 1;
            }
        }
        self.counters().evictions.fetch_add(evicted, Relaxed);
        Ok(block)
    }

    /// Count a point read that searched a block, and whether the block
    /// held what it looked for.
    fn probed(&self, found: bool) {
        let counters = self.counters();
        counters.probes.fetch_add(1, Relaxed);
        if !found {
            counters.probe_misses.fetch_add(1, Relaxed);
        }
    }

    /// Drop every cached block of table `number`, which no longer exists.
    pub fn forget(&self, number: u64) {
        let blocks = self.blocks.pin();
        for shard in &self.shards {
            let mut shard = shard.0.lock().unwrap_or_else(PoisonError::into_inner);
            let shard = &mut *shard;
            let mut freed = 0;
            shard.line.retain(|key| {
                let keep = key.0 != number;
                if !keep {
                    let gone = blocks.remove(key).expect("the line names cached blocks");
                    freed += gone.block.len();
                }
                keep
            });
            shard.used -= freed;
        }
    }

    /// Bytes of blocks currently cached.
    pub fn used(&self) -> usize {
        let used = |s: &Shard| s.0.lock().unwrap_or_else(PoisonError::into_inner).used;
        self.shards.iter().map(used).sum()
    }

    pub fn read_stats(&self) -> ReadStats {
        let sum =
            |f: fn(&Counters) -> &AtomicU64| self.counters.iter().map(|c| f(c).load(Relaxed)).sum();
        ReadStats {
            cache_hits: sum(|c| &c.hits),
            cache_misses: sum(|c| &c.misses),
            cache_evictions: sum(|c| &c.evictions),
            table_probes: sum(|c| &c.probes),
            table_probe_misses: sum(|c| &c.probe_misses),
        }
    }

    /// (bytes cached, blocks read from disk so far)
    #[cfg(test)]
    pub fn stats(&self) -> (usize, u64) {
        (self.used(), self.read_stats().cache_misses)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!("bog-table-{name}-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        path
    }

    fn key(i: u32) -> [u8; 4] {
        i.to_be_bytes()
    }

    /// Keyspace 1 holds even keys 0..2000 over many blocks; keyspace 5 one key.
    fn build(path: &Path) {
        let mut b = TableBuilder::create(path, DEFAULT_BLOCK_SIZE).unwrap();
        b.begin_keyspace(1).unwrap();
        for i in (0..2000).step_by(2) {
            b.push(&key(i), Some(&[1, i as u8])).unwrap();
        }
        b.begin_keyspace(5).unwrap();
        b.push(&key(7), None).unwrap();
        b.finish(42).unwrap();
    }

    #[test]
    fn finds_every_key_and_nothing_else() {
        let path = tmp("find");
        build(&path);
        let t = Table::open(&path, 1).unwrap();
        let cache = BlockCache::new(1 << 20);
        assert_eq!(t.epoch(), 42);
        assert!(t.index[&1].len() > 1, "spans several blocks");

        let get = |ks, k| {
            t.get(ks, &key(k), &cache)
                .unwrap()
                .map(|(b, r)| r.map(|r| b[r].to_vec()))
        };
        for i in 0..2000 {
            let want = (i % 2 == 0).then(|| Some(vec![1, i as u8]));
            assert_eq!(get(1, i), want, "key {i}");
        }
        assert_eq!(get(1, 5000), None, "past the end");
        assert_eq!(get(5, 7), Some(None), "tombstone is a hit");
        assert_eq!(get(5, 6), None, "before the first key");
        assert_eq!(get(9, 0), None, "unknown keyspace");
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn cursor_walks_and_seeks_across_blocks() {
        let path = tmp("cursor");
        build(&path);
        let t = Table::open(&path, 1).unwrap();
        let cache = BlockCache::new(1 << 20);

        let mut c = t.cursor(1, Some(&cache));
        c.start().unwrap();
        let mut n = 0;
        while let Some((k, _)) = c.current() {
            assert_eq!(k, key(n * 2));
            n += 1;
            c.advance().unwrap();
        }
        assert_eq!(n, 1000);

        let mut c = t.cursor(1, None);
        c.seek(&key(501)).unwrap();
        assert_eq!(c.current().unwrap().0, key(502), "next key at or past");
        c.seek(&key(1700)).unwrap();
        assert_eq!(c.current().unwrap().0, key(1700), "skips blocks");
        c.seek(&key(10)).unwrap();
        assert_eq!(c.current().unwrap().0, key(1700), "never moves back");
        c.seek(&key(9999)).unwrap();
        assert!(c.current().is_none());

        let mut empty = t.cursor(9, Some(&cache));
        empty.seek(&key(0)).unwrap();
        assert!(empty.current().is_none());
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn cache_serves_repeat_reads_stays_in_budget_and_forgets() {
        let path = tmp("cache");
        build(&path);
        let t = Table::open(&path, 1).unwrap();

        let cache = BlockCache::new(1 << 20);
        t.get(1, &key(0), &cache).unwrap();
        t.get(1, &key(2), &cache).unwrap();
        assert_eq!(cache.stats().1, 1, "same block: one disk read");
        cache.forget(1);
        assert_eq!(cache.used(), 0);

        let small = BlockCache::new(DEFAULT_BLOCK_SIZE * 2);
        for i in (0..2000).step_by(2) {
            assert!(t.get(1, &key(i), &small).unwrap().is_some());
            assert!(small.stats().0 <= DEFAULT_BLOCK_SIZE * 2);
        }
        std::fs::remove_file(&path).unwrap();
    }

    fn block(len: usize) -> Arc<[u8]> {
        vec![0u8; len].into()
    }

    /// Read block `i` of table 1, 100 bytes long; whether it was cached.
    fn touch(cache: &BlockCache, i: u64) -> bool {
        let mut hit = true;
        let load = || {
            hit = false;
            Ok(block(100))
        };
        cache.get_or_load((1, i), load).unwrap();
        hit
    }

    #[test]
    fn blocks_read_again_outlive_blocks_read_once() {
        // room for ten blocks, in one shard
        let cache = BlockCache::new(1000);
        assert!(!touch(&cache, 0));
        assert!(!touch(&cache, 1));
        assert!(touch(&cache, 0), "read again: spared once");
        // a scan of blocks nothing returns to, longer than the room left
        for i in 100..112 {
            assert!(!touch(&cache, i));
            assert!(cache.used() <= 1000);
        }
        assert!(touch(&cache, 0), "outlived the scan");
        assert!(!touch(&cache, 1), "read once: evicted by it");
        // spared once per read, not for ever: a lap of the cache later
        // it is gone
        for i in 200..230 {
            touch(&cache, i);
        }
        assert!(!touch(&cache, 0));

        let stats = cache.read_stats();
        assert_eq!(stats.cache_hits, 2);
        assert_eq!(stats.cache_misses, 2 + 12 + 1 + 30 + 1);
        assert_eq!(stats.cache_misses - stats.cache_evictions, 10, "full");
    }

    #[test]
    fn a_large_cache_is_sharded_and_stays_in_budget_under_threads() {
        let capacity = 64 << 20;
        let cache = BlockCache::new(capacity);
        assert_eq!(cache.shards.len(), 16);
        assert_eq!(BlockCache::new(1 << 40).shards.len(), MAX_SHARDS);
        assert_eq!(BlockCache::new(0).shards.len(), 1);

        // four times the budget, read by eight threads at once
        let blocks = (4 * capacity / (64 << 10)) as u64;
        std::thread::scope(|s| {
            for t in 0..8u64 {
                let cache = &cache;
                s.spawn(move || {
                    for i in 0..blocks {
                        let key = (t % 2, (i * 7 + t) % blocks);
                        let got = cache.get_or_load(key, || Ok(block(64 << 10))).unwrap();
                        assert_eq!(got.len(), 64 << 10);
                    }
                });
            }
        });
        assert!(cache.used() <= capacity);
        let stats = cache.read_stats();
        assert_eq!(stats.cache_hits + stats.cache_misses, 8 * blocks);
        assert!(stats.cache_evictions > 0);

        cache.forget(0);
        cache.forget(1);
        assert_eq!(cache.used(), 0);
        assert!(cache.blocks.pin().is_empty());
    }

    #[test]
    fn point_reads_count_the_blocks_they_search_in_vain() {
        let path = tmp("probes");
        build(&path);
        let t = Table::open(&path, 1).unwrap();
        let cache = BlockCache::new(1 << 20);
        assert!(t.get(1, &key(10), &cache).unwrap().is_some());
        // odd keys are absent, but fall inside a block
        assert!(t.get(1, &key(11), &cache).unwrap().is_none());
        // no such keyspace: no block is read
        assert!(t.get(3, &key(10), &cache).unwrap().is_none());
        let stats = cache.read_stats();
        assert_eq!((stats.table_probes, stats.table_probe_misses), (2, 1));
        assert_eq!((stats.cache_hits, stats.cache_misses), (1, 1));
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn index_frames_round_trip_and_damage_is_caught() {
        let path = tmp("frames");
        let mut b = TableBuilder::create(&path, DEFAULT_BLOCK_SIZE).unwrap();
        b.begin_keyspace(1).unwrap();
        for i in 0..300 {
            b.push(&key(i), Some(&[1, i as u8])).unwrap();
        }
        b.index_frame(1, "zone", b"zone frame").unwrap();
        b.index_frame(1, "other", b"").unwrap();
        b.begin_keyspace(2).unwrap();
        b.push(&key(0), None).unwrap();
        b.finish(9).unwrap();

        let t = Table::open(&path, 1).unwrap();
        assert_eq!(
            t.aux_frame(1, "zone").unwrap().as_deref(),
            Some(&b"zone frame"[..])
        );
        assert_eq!(t.aux_frame(1, "other").unwrap().as_deref(), Some(&b""[..]));
        assert_eq!(t.aux_frame(2, "zone").unwrap(), None);
        // the frames sit between blocks without disturbing them
        let mut c = t.cursor(1, None);
        c.start().unwrap();
        let mut n = 0;
        while c.current().is_some() {
            n += 1;
            c.advance().unwrap();
        }
        assert_eq!(n, 300);
        let cache = BlockCache::new(1 << 20);
        assert!(t.get(2, &key(0), &cache).unwrap().is_some());

        let mut bytes = std::fs::read(&path).unwrap();
        let at = bytes.windows(10).position(|w| w == b"zone frame").unwrap();
        bytes[at] ^= 0xff;
        std::fs::write(&path, &bytes).unwrap();
        let t = Table::open(&path, 1).unwrap();
        assert!(matches!(t.aux_frame(1, "zone"), Err(Error::Corrupt { .. })));
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn damage_is_caught_at_open_or_at_read() {
        let path = tmp("damage");
        build(&path);
        let good = std::fs::read(&path).unwrap();

        // a flipped data byte fails only the reads of that block
        let mut bytes = good.clone();
        bytes[MAGIC.len() + 10] ^= 0xff;
        std::fs::write(&path, &bytes).unwrap();
        let t = Table::open(&path, 1).unwrap();
        let cache = BlockCache::new(1 << 20);
        assert!(matches!(
            t.get(1, &key(0), &cache),
            Err(Error::Corrupt { .. })
        ));
        let mut c = t.cursor(1, None);
        assert!(matches!(c.start(), Err(Error::Corrupt { .. })));
        assert!(t.get(1, &key(1998), &cache).unwrap().is_some());

        // a flipped index byte fails the open
        let mut bytes = good.clone();
        let at = bytes.len() - FOOTER - 3;
        bytes[at] ^= 0xff;
        std::fs::write(&path, &bytes).unwrap();
        assert!(matches!(Table::open(&path, 1), Err(Error::Corrupt { .. })));
        std::fs::remove_file(&path).unwrap();
    }

    /// Rows whose keys share long prefixes and differ in length, as a
    /// group's do, with tombstones and empty values among them.
    fn grouped_rows() -> Vec<(Vec<u8>, Option<Vec<u8>>)> {
        let mut rows = Vec::new();
        for group in 0..40u32 {
            let prefix = format!("group-{group:04}/").into_bytes();
            // a key that is a prefix of the ones after it
            rows.push((prefix.clone(), Some(Vec::new())));
            for member in 0..(group * 7 % 90) {
                let mut key = prefix.clone();
                key.extend(format!("{member:03}").bytes());
                key.extend(std::iter::repeat_n(b'x', (member % 5) as usize * 30));
                let value = match member % 4 {
                    0 => None,
                    1 => Some(Vec::new()),
                    _ => Some(vec![member as u8; (member % 11) as usize]),
                };
                rows.push((key, value));
            }
        }
        rows.sort();
        rows
    }

    #[test]
    fn keys_sharing_prefixes_read_back_whole_in_both_directions() {
        // small blocks, so restarts and block boundaries fall everywhere
        for block_size in [64, 300, DEFAULT_BLOCK_SIZE] {
            let path = tmp(&format!("prefix-{block_size}"));
            let rows = grouped_rows();
            let mut b = TableBuilder::create(&path, block_size).unwrap();
            b.begin_keyspace(3).unwrap();
            for (k, v) in &rows {
                b.push(k, v.as_deref()).unwrap();
            }
            b.finish(1).unwrap();
            let t = Table::open(&path, 1).unwrap();
            let cache = BlockCache::new(1 << 20);

            // point reads: every key, and keys that are not there
            for (k, v) in &rows {
                let got = t
                    .get(3, k, &cache)
                    .unwrap()
                    .map(|(b, r)| r.map(|r| b[r].to_vec()));
                assert_eq!(
                    got.as_ref(),
                    Some(v),
                    "key {:?}",
                    String::from_utf8_lossy(k)
                );
                let mut absent = k.clone();
                absent.push(0);
                if rows
                    .binary_search_by(|(other, _)| other.cmp(&absent))
                    .is_err()
                {
                    assert!(t.get(3, &absent, &cache).unwrap().is_none());
                }
            }
            assert!(t.get(3, b"", &cache).unwrap().is_none(), "before every key");
            assert!(
                t.get(3, b"zzz", &cache).unwrap().is_none(),
                "past every key"
            );

            let row = |c: &TableCursor| {
                c.current()
                    .map(|(k, v)| (k.to_vec(), v.map(<[u8]>::to_vec)))
            };

            // forward
            let mut c = t.cursor(3, Some(&cache));
            c.start().unwrap();
            let mut forward = Vec::new();
            while let Some(r) = row(&c) {
                forward.push(r);
                c.advance().unwrap();
            }
            assert_eq!(forward, rows);

            // backward
            let mut c = t.cursor(3, Some(&cache));
            c.start_back().unwrap();
            let mut backward = Vec::new();
            while let Some(r) = row(&c) {
                backward.push(r);
                c.retreat().unwrap();
            }
            backward.reverse();
            assert_eq!(backward, rows);

            // seeks, from the start and from wherever the last one left
            // the cursor, to keys present and absent
            let mut walking = t.cursor(3, Some(&cache));
            for (i, (k, _)) in rows.iter().enumerate().step_by(7) {
                let mut probe = k.clone();
                let want = if i % 2 == 0 {
                    i
                } else {
                    probe.push(0);
                    rows.partition_point(|(other, _)| other < &probe)
                };
                let mut fresh = t.cursor(3, Some(&cache));
                fresh.seek(&probe).unwrap();
                walking.seek(&probe).unwrap();
                assert_eq!(row(&fresh), rows.get(want).cloned(), "fresh seek {i}");
                assert_eq!(row(&walking), rows.get(want).cloned(), "walking seek {i}");

                let mut back = t.cursor(3, Some(&cache));
                back.seek_back(&probe).unwrap();
                let want_back = rows.partition_point(|(other, _)| other <= &probe);
                assert_eq!(
                    row(&back),
                    want_back.checked_sub(1).map(|i| rows[i].clone()),
                    "seek back {i}"
                );
            }
            std::fs::remove_file(&path).unwrap();
        }
    }

    #[test]
    fn shared_prefixes_and_short_headers_make_a_smaller_table() {
        let path = tmp("smaller");
        // forty groups of two hundred members, each with a count: the
        // shape of a group view's state
        let mut rows = Vec::new();
        for group in 0..40u32 {
            for member in 0..200u32 {
                let key = format!("group-{group:04}/{member:03}").into_bytes();
                rows.push((key, Some(1u64.to_be_bytes().to_vec())));
            }
        }
        let mut b = TableBuilder::create(&path, DEFAULT_BLOCK_SIZE).unwrap();
        b.begin_keyspace(3).unwrap();
        for (k, v) in &rows {
            b.push(k, v.as_deref()).unwrap();
        }
        b.finish(1).unwrap();
        let t = Table::open(&path, 1).unwrap();
        // what the entries cost with whole keys and two `u32` lengths
        let plain: usize = rows
            .iter()
            .map(|(k, v)| 8 + k.len() + 1 + v.as_ref().map_or(0, Vec::len))
            .sum();
        assert!(
            (t.size() as usize) < plain / 2,
            "{} bytes on disk against {plain} unshared",
            t.size()
        );
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn a_damaged_block_is_an_error_not_a_panic() {
        // too short for a restart count, and a count the block cannot hold
        assert!(block_layout(&[1, 2]).is_err());
        assert!(block_layout(&[0, 0, 0, 232, 3, 0, 0]).is_err());

        // one entry, key "ab", value "c", and its restart
        let mut block = vec![0, 2, 2, b'a', b'b', b'c'];
        block.extend(0u32.to_le_bytes());
        block.extend(1u32.to_le_bytes());
        let (end, restarts) = block_layout(&block).unwrap();
        assert_eq!((end, restarts), (6, 1));
        assert_eq!(restart_before(&block, end, restarts, b"ab"), Ok(Some(0)));
        assert_eq!(restart_before(&block, end, restarts, b"aa"), Ok(None));

        // a key or value running past the entries, a varint that never
        // ends, a restart that shares bytes with nothing, and a restart
        // pointing outside the entries
        for (at, byte) in [(1, 9), (2, 40), (0, 0x80), (0, 1), (6, 77)] {
            let mut bad = block.clone();
            bad[at] = byte;
            let walked = entry_at(&bad, end, 0).map(|e| e.map(|e| e.next));
            let found = restart_before(&bad, end, restarts, b"ab");
            assert!(
                walked.is_err() || found.is_err(),
                "byte {at} set to {byte}: {walked:?} {found:?}"
            );
        }
    }
}
