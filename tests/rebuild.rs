//! A rebuild of derived state sizes its transactions by what the rows
//! turn into, so a schema whose rows fan out wide rebuilds within the
//! same transaction limit as one whose rows do not.

use bog::schema::{Declare, GroupView, MapView, Schema, Table};

/// Entries each row becomes.
const FAN_OUT: u32 = 200;
const ROWS: u32 = 2000;
const NARROW: u32 = 50_000;
const LIMIT: usize = 4 << 20;

#[derive(Schema)]
struct Wide {
    /// Rows that become one entry each, rebuilt first: by the end of
    /// them a rebuild is taking its largest steps.
    narrow: Table<u32, u32>,
    #[view]
    narrow_count: bog::schema::ValueView<i64>,
    rows: Table<u32, u32>,
    /// Bucket -> (row, value), `FAN_OUT` entries a row.
    #[view]
    spread: GroupView<u32, (u32, u32)>,
    #[view]
    count: MapView<u32, i64>,
}

impl Declare for Wide {
    fn declare(b: &mut WideBuilder) {
        b.narrow_count.define(&b.narrow.count());
        let spread = b
            .rows
            .entries()
            .flat_map(|(k, v)| (0..FAN_OUT).map(|i| (i, (*k, *v))).collect::<Vec<_>>())
            .key_by(|(bucket, _)| *bucket)
            .map(|(_, row)| *row);
        b.spread.define(&spread);
        b.count.define(&spread.count());
    }
}

fn open(dir: &std::path::Path, version: u64) -> bog::Result<bog::Db<Wide>> {
    Wide::open(dir)
        .version(version)
        .options_with(|o| o.tx_memory_limit = LIMIT)
        .build()
}

#[test]
fn a_wide_fan_out_rebuilds_within_the_transaction_limit() {
    let dir = std::env::temp_dir().join(format!("bog-rebuild-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    {
        let db = open(&dir, 0).unwrap();
        db.write(|tx| tx.narrow.extend((0..NARROW).map(|k| (k, k))))
            .unwrap();
        // a few rows a commit: each is 200 entries, twice over
        for chunk in (0..ROWS).collect::<Vec<_>>().chunks(10) {
            db.write(|tx| tx.rows.extend(chunk.iter().map(|&k| (k, k * 3))))
                .unwrap();
        }
        // every row at once would not fit: this is what a rebuild in
        // fixed chunks of rows would attempt
        let all = db.write(|tx| tx.rows.extend((0..ROWS).map(|k| (k, k * 5))));
        assert!(matches!(all, Err(bog::Error::OutOfMemory(_))), "{all:?}");
    }
    // a new version: every view is rebuilt from the table
    let db = open(&dir, 1).unwrap();
    db.read(|r| {
        assert_eq!(r.narrow_count.get().unwrap(), Some(NARROW as i64));
        for bucket in [0, FAN_OUT - 1] {
            assert_eq!(r.count.get(&bucket).unwrap(), Some(ROWS as i64));
            assert_eq!(r.spread.count(&bucket).unwrap(), ROWS as i64);
        }
        let first: Vec<_> = r.spread.members(&7).take(2).map(|v| v.unwrap()).collect();
        assert_eq!(first, [(0, 0), (1, 3)]);
    });
    assert!(db.store().stats().tx_bytes == 0);
    drop(db);
    let _ = std::fs::remove_dir_all(&dir);
}
