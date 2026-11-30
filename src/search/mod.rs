//! Search over doc spaces: a [`Docs`] view numbers the keys of a keyed
//! stream, and every index over the space ([`SetIndex`], [`Column`],
//! [`Link`], [`TextIndex`]) is defined from it and read in its
//! [`Doc`] numbers, so that their sets combine as [`Bitmap`]s and
//! [`DocSet`]s. [`SearchView`] is a text index over a space of its own,
//! read by key.

mod bitmap;
pub use bitmap::{Bitmap, Container, Dense};

mod collect;
pub use collect::{
    All, Collector, Count, Facet, Scorer, Span, TopBy, TopScored, collect, top_scored,
};

mod column;
pub use column::{Block as ColumnBlock, Column, ColumnAt, ColumnCursor, ColumnRead, ColumnSlot};

mod doc;
pub use doc::Doc;

mod docset;
pub use docset::{And, AndAll, AndNot, BitmapDocs, DocSet, Or};

mod docs;
pub use docs::{Docs, DocsAt, DocsRead, DocsSlot};

mod link;
pub use link::{Link, LinkAt, LinkRead, LinkSlot};

mod index;
pub use index::{Block, PostingBlocks};

mod set;
pub use set::{RangeIndex, SetAt, SetIndex, SetIndexRead, SetSlot};

mod preset;
pub use preset::{SearchHandle, SearchRead, SearchSlot, SearchView};

mod text;
pub use text::{Bm25, Bm25Scorer, Posting, PostingCursor, TextAt, TextIndex, TextRead, TextSlot};

mod tokenize;
pub use tokenize::{Simple, Tokenizer, intern};
