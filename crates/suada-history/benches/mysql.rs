//! One turn's save on a long session, with the history in the JSON column
//! (rewritten whole) and in a row per message (the changed rows only).
//! Needs `SUADA_MYSQL_URL`; run with
//! `cargo bench -p suada-history --features mysql`.

// Bench helpers are not `#[test]` fns, so clippy's test exemption misses them.
#![expect(clippy::unwrap_used, clippy::print_stderr)]

use std::sync::OnceLock;

use divan::{AllocProfiler, Bencher};
use sqlx::AssertSqlSafe;
use sqlx::mysql::MySqlPool;
use suada_core::{Message, SessionManager as _};
use suada_history::{MySqlSessions, TableName};
use tokio::runtime::Runtime;

#[global_allocator]
static ALLOC: AllocProfiler = AllocProfiler::system();

fn main() {
    divan::main();
}

fn runtime() -> &'static Runtime {
    static RT: OnceLock<Runtime> = OnceLock::new();
    RT.get_or_init(|| {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
    })
}

/// A history of `n` messages of about 500 bytes each.
fn history(n: usize) -> Vec<Message> {
    let body = "lorem ipsum dolor sit amet ".repeat(18);
    (0..n)
        .map(|i| {
            if i % 2 == 0 {
                Message::user(format!("{i}: {body}"))
            } else {
                Message::assistant(format!("{i}: {body}"))
            }
        })
        .collect()
}

/// Saves `len` messages then times saving them again with the last two
/// changed, as each turn does. Tables are made for the run and dropped.
fn bench_turn(bencher: Bencher<'_, '_>, len: usize, rows: bool) {
    let Ok(url) = std::env::var("SUADA_MYSQL_URL") else {
        eprintln!("skipped: set SUADA_MYSQL_URL to bench the MySQL store");
        return;
    };
    let rt = runtime();
    // The process ID keeps parallel runs apart (fastrand's seed may not).
    let id = format!("{:x}_{:08x}", std::process::id(), fastrand::u32(..));
    let (sessions, messages) = (format!("bench_s_{id}"), format!("bench_m_{id}"));
    let pool = rt.block_on(MySqlPool::connect(&url)).unwrap();
    let _tables = Tables {
        pool: pool.clone(),
        drop: format!("DROP TABLE IF EXISTS {sessions}, {messages}"),
    };
    let mut store = MySqlSessions::new(pool.clone()).with_table(TableName::new(&sessions).unwrap());
    if rows {
        store = store.with_message_table(TableName::new(&messages).unwrap());
    }
    rt.block_on(store.migrate()).unwrap();
    let mut turn = history(len);
    rt.block_on(store.save_history("k", &turn)).unwrap();
    let mut n = 0u64;
    bencher.bench_local(|| {
        n += 1;
        let at = turn.len() - 2;
        for message in &mut turn[at..] {
            message.content = format!("turn {n}");
        }
        rt.block_on(store.save_history("k", &turn)).unwrap();
    });
}

/// Drops a run's tables, a failed run's too.
struct Tables {
    pool: MySqlPool,
    drop: String,
}

impl Drop for Tables {
    fn drop(&mut self) {
        let drop = sqlx::raw_sql(AssertSqlSafe(std::mem::take(&mut self.drop)));
        if let Err(err) = runtime().block_on(drop.execute(&self.pool)) {
            eprintln!("could not drop the bench tables: {err}");
        }
    }
}

#[divan::bench(args = [20, 200, 2000], sample_count = 30)]
fn json_column(bencher: Bencher<'_, '_>, len: usize) {
    bench_turn(bencher, len, false);
}

#[divan::bench(args = [20, 200, 2000], sample_count = 30)]
fn message_rows(bencher: Bencher<'_, '_>, len: usize) {
    bench_turn(bencher, len, true);
}
