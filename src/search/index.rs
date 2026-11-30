//! [`PostingBlocks`]: the per-run block-max index on a text index's
//! postings keyspace.

use crate::{dataflow::Delta, store::codec::Codec, store::index::RunIndex};

use super::{doc::Doc, text::Posting};

/// Postings per block.
const BLOCK: usize = 128;

/// One block of a term's postings in one run: its doc range, the
/// largest term frequency, and the shortest doc. Since BM25 grows with
/// term frequency and shrinks with length, `(max_tf, min_dl)` bounds
/// every score in the block under any parameters.
pub struct Block<S> {
    pub term: u64,
    pub first: Doc<S>,
    pub last: Doc<S>,
    pub max_tf: u32,
    pub min_dl: u32,
}

impl<S> Clone for Block<S> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<S> Copy for Block<S> {}
impl<S> std::fmt::Debug for Block<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Block")
            .field("term", &self.term)
            .field("first", &self.first)
            .field("last", &self.last)
            .field("max_tf", &self.max_tf)
            .field("min_dl", &self.min_dl)
            .finish()
    }
}

/// The [`RunIndex`] every text index registers on its postings: blocks
/// in `(term, first)` order, so a term's blocks are one contiguous slice.
pub struct PostingBlocks<S> {
    blocks: Vec<Block<S>>,
    /// The block being filled, and how many postings it holds.
    open: Option<(Block<S>, usize)>,
}

impl<S> Default for PostingBlocks<S> {
    fn default() -> Self {
        PostingBlocks {
            blocks: Vec::new(),
            open: None,
        }
    }
}

impl<S> PostingBlocks<S> {
    /// The blocks of `term` in this run, in doc order.
    pub fn blocks_for(&self, term: u64) -> &[Block<S>] {
        let lo = self.blocks.partition_point(|b| b.term < term);
        let hi = lo + self.blocks[lo..].partition_point(|b| b.term == term);
        &self.blocks[lo..hi]
    }

    pub fn blocks(&self) -> &[Block<S>] {
        &self.blocks
    }
}

impl<S: 'static> RunIndex<Posting<S>, Delta> for PostingBlocks<S> {
    const NAME: &'static str = "posting-blocks";

    fn push(&mut self, key: &Posting<S>, value: Option<&Delta>) {
        let &(term, doc, dl) = key;
        // a block closes at `BLOCK` postings or at a term change
        let fresh = match &self.open {
            Some((b, n)) => b.term != term || *n == BLOCK,
            None => true,
        };
        if fresh {
            if let Some((b, _)) = self.open.take() {
                self.blocks.push(b);
            }
            self.open = Some((
                Block {
                    term,
                    first: doc,
                    last: doc,
                    max_tf: 0,
                    min_dl: u32::MAX,
                },
                0,
            ));
        }
        let (b, n) = self.open.as_mut().expect("opened above");
        b.last = doc;
        // only positive rows can raise a score; a retraction in this run
        // only lowers what an older run holds
        if let Some(&tf) = value
            && tf > 0
        {
            b.max_tf = b.max_tf.max(tf as u32);
            b.min_dl = b.min_dl.min(dl);
        }
        *n += 1;
    }

    fn finish(&mut self) -> bool {
        if let Some((b, _)) = self.open.take() {
            self.blocks.push(b);
        }
        true
    }

    fn resident_bytes(&self) -> usize {
        self.blocks.capacity() * size_of::<Block<S>>()
    }

    fn encode(&self, out: &mut Vec<u8>) -> bool {
        (self.blocks.len() as u32).encode(out);
        for b in &self.blocks {
            b.term.encode(out);
            b.first.encode(out);
            b.last.encode(out);
            b.max_tf.encode(out);
            b.min_dl.encode(out);
        }
        true
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        let mut p = bytes;
        let n = u32::decode(&mut p).ok()?;
        let mut blocks = Vec::with_capacity(n as usize);
        for _ in 0..n {
            blocks.push(Block {
                term: u64::decode(&mut p).ok()?,
                first: Doc::decode(&mut p).ok()?,
                last: Doc::decode(&mut p).ok()?,
                max_tf: u32::decode(&mut p).ok()?,
                min_dl: u32::decode(&mut p).ok()?,
            });
        }
        p.is_empty().then_some(PostingBlocks { blocks, open: None })
    }
}
