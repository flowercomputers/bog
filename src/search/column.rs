//! [`Column`]: a value per doc, read by doc number.

use std::{borrow::Cow, cell::OnceCell, marker::PhantomData, ops::Deref, sync::Arc};

use crate::{
    dataflow::state::Declare,
    dataflow::{Bag, Buffer, Fingerprint, Nary, NodeRef},
    error::Result,
    schema::{
        At, Data, Keyed, KeyedFeed, Root, Rows, Shared,
        view::{SlotCore, ViewDecl},
    },
    store::merge::{Change, Mergeless},
    store::txn::{KeyspaceId, WriteTx},
};

use super::doc::{Doc, shared};

/// Docs to a block.
const SHIFT: u32 = 10;
const MASK: u32 = (1 << SHIFT) - 1;

/// A block of a column: the values of 1024 consecutive docs, to the
/// last doc that has one.
pub type Block<T> = Vec<Option<T>>;

/// A value of `T` per doc of `S`, kept in blocks of consecutive docs:
/// what a sort key, a stored field or a doc's public key is read from
/// once a query has its doc numbers. A read costs an index into a
/// decoded block the store shares, not a lookup by key.
///
/// Defined from a numbered stream ([`Docs`](super::Docs), or anything
/// keyed by [`Doc`]) and a function giving each row's value, `None`
/// for a doc without one.
pub struct Column<S, T>(PhantomData<fn() -> (S, T)>);

/// The keyspace of a [`Column`].
pub struct ColumnAt<S: 'static, T: 'static + Send + Clone> {
    pub(crate) blocks: KeyspaceId<u32, Mergeless<Block<T>>>,
    _s: PhantomData<fn() -> S>,
}

impl<S, T: Send + Clone> Clone for ColumnAt<S, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<S, T: Send + Clone> Copy for ColumnAt<S, T> {}

/// A row's effect on its doc's value as it arrives (`true`) or leaves.
/// A doc's leaving rows are folded before its arriving ones.
pub(crate) type Fold<R, T> = Box<dyn Fn(&mut Option<T>, &R, bool) + Send + Sync>;

const WINDOW: usize = 1024;

/// The node keeping a column. Emits each doc's value as it changes.
pub(crate) struct Cols<S: 'static, R, T: 'static + Send + Clone> {
    at: ColumnAt<S, T>,
    fold: Fold<R, T>,
}

impl<S: 'static, R: Data, T: Data> Cols<S, R, T> {
    fn run(
        &mut self,
        tx: &mut WriteTx,
        batches: &[&Bag<(Doc<S>, R)>],
        out: &mut Bag<(Doc<S>, T)>,
    ) -> Result<()> {
        let mut moves: Vec<(Doc<S>, bool, &R)> = Vec::new();
        for b in batches {
            for ((doc, row), d) in b.diffs() {
                moves.push((*doc, d > 0, row));
            }
        }
        moves.sort_by_key(|m| (m.0, m.1));
        let block = |i: usize| moves[i].0.number() >> SHIFT;

        let mut i = 0;
        while i < moves.len() {
            let mut groups: Vec<(std::ops::Range<usize>, Option<Block<T>>)> = Vec::new();
            {
                let mut ks = tx.keyspace(self.at.blocks);
                let mut lookup = ks.lookup();
                while i < moves.len() && groups.len() < WINDOW {
                    let n = block(i);
                    let mut j = i + 1;
                    while j < moves.len() && block(j) == n {
                        j += 1;
                    }
                    groups.push((i..j, lookup.get(&n)?.map(Cow::into_owned)));
                    i = j;
                }
            }
            let mut ks = tx.keyspace(self.at.blocks);
            for (rows, old) in groups {
                let n = block(rows.start);
                let mut new = old.clone().unwrap_or_default();
                let mut at = rows.start;
                while at < rows.end {
                    let doc = moves[at].0;
                    let slot = (doc.number() & MASK) as usize;
                    if new.len() <= slot {
                        new.resize(slot + 1, None);
                    }
                    let before = new[slot].clone();
                    while at < rows.end && moves[at].0 == doc {
                        (self.fold)(&mut new[slot], moves[at].2, moves[at].1);
                        at += 1;
                    }
                    if before != new[slot] {
                        if let Some(v) = before {
                            out.push((doc, v), -1);
                        }
                        if let Some(v) = &new[slot] {
                            out.push((doc, v.clone()), 1);
                        }
                    }
                }
                while new.last().is_some_and(Option::is_none) {
                    new.pop();
                }
                let change = match (old, new.is_empty()) {
                    (None, true) => continue,
                    (None, false) => Change::Insert(new),
                    (Some(o), true) => Change::Delete(o),
                    (Some(o), false) if o == new => continue,
                    (Some(o), false) => Change::Replace(o, new),
                };
                ks.absorb(n, change)?;
            }
        }
        Ok(())
    }
}

impl<S: 'static, R: Data, T: Data> Nary for Cols<S, R, T> {
    type Takes = Bag<(Doc<S>, R)>;
    type Gives = Bag<(Doc<S>, T)>;
    type State = ();

    fn state(&self) {}

    fn keyspaces(&self) -> Vec<Declare> {
        vec![Declare::derived(self.at.blocks)]
    }

    fn fingerprint(&self, fp: &mut Fingerprint) {
        fp.write_u64(self.at.blocks.raw());
    }

    fn eval(&mut self, tx: &mut WriteTx, batches: &[&Self::Takes], out: &mut Self::Gives) {
        if self.run(tx, batches, out).is_err() {
            Buffer::clear(out);
        }
    }
}

/// A column under `name`, folded from the rows `inputs` give.
pub(crate) fn build<S: 'static, R: Data, T: Data>(
    build: &Shared,
    name: &str,
    inputs: &[NodeRef<Bag<(Doc<S>, R)>>],
    fold: Fold<R, T>,
) -> (ColumnAt<S, T>, NodeRef<Bag<(Doc<S>, T)>>) {
    let mut b = build.borrow_mut();
    let at = ColumnAt {
        blocks: b.id(name),
        _s: PhantomData,
    };
    let node = b.graph.nary(inputs, Cols { at, fold });
    (at, node)
}

/// The builder slot of a [`Column`]: `define` it, then it is a
/// [`Keyed`] stream of each doc's value.
pub struct ColumnSlot<S: 'static, T: Data> {
    core: SlotCore<Doc<S>, T>,
    head: OnceCell<Keyed<Doc<S>, T>>,
    at: OnceCell<ColumnAt<S, T>>,
}

impl<S: 'static, T: Data> ColumnSlot<S, T> {
    /// Keep `value` of each doc's row.
    pub fn define<R: Data>(
        &self,
        from: &impl KeyedFeed<Doc<S>, R>,
        value: impl Fn(&R) -> Option<T> + Send + Sync + 'static,
    ) {
        self.core.defining();
        let inputs = from.inputs();
        let (at, node) = build(
            &self.core.build,
            &self.core.name,
            &inputs,
            Box::new(move |slot, row, arrives| {
                *slot = match arrives {
                    true => value(row),
                    false => None,
                }
            }),
        );
        let head = Rows::rooted(
            Root::at(node),
            self.core.build.clone(),
            self.core.name.clone(),
            None,
        );
        let _ = self.head.set(head);
        let _ = self.at.set(at);
    }
}

impl<S: 'static, T: Data> Deref for ColumnSlot<S, T> {
    type Target = Keyed<Doc<S>, T>;
    fn deref(&self) -> &Keyed<Doc<S>, T> {
        self.head.get().unwrap_or_else(|| self.core.undefined())
    }
}

impl<S: 'static, T: Data> ViewDecl for Column<S, T> {
    type Slot = ColumnSlot<S, T>;
    type Handle = ColumnAt<S, T>;
    type Read<'a> = ColumnRead<'a, S, T>;

    fn open(name: Arc<str>, build: &Shared) -> Self::Slot {
        ColumnSlot {
            core: SlotCore::new(name, build),
            head: OnceCell::new(),
            at: OnceCell::new(),
        }
    }

    fn finish(slot: Self::Slot) -> Self::Handle {
        match slot.at.into_inner() {
            Some(at) => at,
            None => slot.core.undefined(),
        }
    }

    fn read<'a>(h: &'a Self::Handle, at: At<'a>) -> Self::Read<'a> {
        ColumnRead::new(*h, at)
    }
}

/// The reads of a [`Column`].
pub struct ColumnRead<'a, S: 'static, T: 'static + Send + Clone> {
    at: At<'a>,
    h: ColumnAt<S, T>,
}

impl<S, T: Send + Clone> Clone for ColumnRead<'_, S, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<S, T: Send + Clone> Copy for ColumnRead<'_, S, T> {}

impl<'a, S: 'static, T: Data> ColumnRead<'a, S, T> {
    pub(crate) fn new(h: ColumnAt<S, T>, at: At<'a>) -> Self {
        ColumnRead { at, h }
    }

    /// The block holding the docs numbered `n * 1024` on, if any of
    /// them has a value.
    pub fn block(&self, n: u32) -> Result<Option<Arc<Block<T>>>> {
        shared(self.at, self.h.blocks, &n)
    }

    /// `doc`'s value. For many docs, a [`cursor`](Self::cursor) reads
    /// each block once.
    pub fn get(&self, doc: Doc<S>) -> Result<Option<T>> {
        let block = self.block(doc.number() >> SHIFT)?;
        Ok(block.and_then(|b| b.get((doc.number() & MASK) as usize).cloned().flatten()))
    }

    /// A reader that keeps the block it last read: for the values of
    /// many docs, fastest in doc order.
    pub fn cursor(&self) -> ColumnCursor<'a, S, T> {
        ColumnCursor {
            read: *self,
            held: None,
        }
    }
}

/// A [`Column`] reader holding its last block. See
/// [`ColumnRead::cursor`].
pub struct ColumnCursor<'a, S: 'static, T: 'static + Send + Clone> {
    read: ColumnRead<'a, S, T>,
    held: Option<(u32, Option<Arc<Block<T>>>)>,
}

impl<S: 'static, T: Data> ColumnCursor<'_, S, T> {
    /// `doc`'s value.
    pub fn get(&mut self, doc: Doc<S>) -> Result<Option<&T>> {
        let n = doc.number() >> SHIFT;
        if self.held.as_ref().is_none_or(|h| h.0 != n) {
            self.held = Some((n, self.read.block(n)?));
        }
        let block = self.held.as_ref().and_then(|h| h.1.as_ref());
        Ok(block.and_then(|b| b.get((doc.number() & MASK) as usize)?.as_ref()))
    }
}
