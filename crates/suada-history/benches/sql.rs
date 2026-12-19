//! One turn's save on a long session, and a read of it, in Postgres and
//! `SQLite`. Postgres needs `SUADA_POSTGRES_URL`; run with
//! `cargo bench -p suada-history --features postgres,sqlite --bench sql`.

// Bench helpers are not `#[test]` fns, so clippy's test exemption misses them.
#![expect(clippy::unwrap_used, clippy::print_stderr)]

use std::sync::OnceLock;

use divan::{AllocProfiler, Bencher};
use sqlx::AssertSqlSafe;
use sqlx::postgres::PgPool;
use sqlx::sqlite::{SqliteConnectOptions, SqliteJournalMode, SqlitePool};
use suada_core::{Message, SessionManager as _};
use suada_history::{PostgresSessions, SqlBackend, SqlSessions, SqliteSessions, TableName};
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

/// Saves `len` messages, then times saving them again with the last two
/// changed, as each turn does.
fn save<DB: SqlBackend>(bencher: Bencher<'_, '_>, store: &SqlSessions<DB>, len: usize) {
    let rt = runtime();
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

fn read<DB: SqlBackend>(bencher: Bencher<'_, '_>, store: &SqlSessions<DB>, len: usize) {
    let rt = runtime();
    rt.block_on(store.migrate()).unwrap();
    rt.block_on(store.save_history("k", &history(len))).unwrap();
    bencher.bench_local(|| rt.block_on(store.history("k")).unwrap());
}

/// A name no other run uses (fastrand's seed alone may repeat).
fn unique() -> String {
    format!("bench_{:x}_{:08x}", std::process::id(), fastrand::u32(..))
}

fn with_postgres(bench: impl FnOnce(&PostgresSessions)) {
    struct Tables(PgPool, String);
    impl Drop for Tables {
        fn drop(&mut self) {
            let sql = format!("DROP TABLE IF EXISTS {0}_s, {0}_m", self.1);
            let drop = sqlx::raw_sql(AssertSqlSafe(sql));
            if let Err(err) = runtime().block_on(drop.execute(&self.0)) {
                eprintln!("could not drop the bench tables: {err}");
            }
        }
    }

    let Ok(url) = std::env::var("SUADA_POSTGRES_URL") else {
        eprintln!("skipped: set SUADA_POSTGRES_URL to bench the Postgres store");
        return;
    };
    let pool = runtime().block_on(PgPool::connect(&url)).unwrap();
    let tables = Tables(pool.clone(), unique());
    let name = |suffix| TableName::new(format!("{}_{suffix}", tables.1)).unwrap();
    bench(&PostgresSessions::new(pool).with_tables(name("s"), name("m")));
}

/// A database file in `WAL` mode, synced at checkpoints: `SQLite`'s advice
/// for an application.
fn with_sqlite(bench: impl FnOnce(&SqliteSessions)) {
    let path = std::env::temp_dir().join(format!("{}.db", unique()));
    let options = SqliteConnectOptions::new()
        .filename(&path)
        .create_if_missing(true)
        .journal_mode(SqliteJournalMode::Wal)
        .synchronous(sqlx::sqlite::SqliteSynchronous::Normal);
    let rt = runtime();
    let pool = rt.block_on(SqlitePool::connect_with(options)).unwrap();
    bench(&SqliteSessions::new(pool.clone()));
    rt.block_on(pool.close());
    if let Err(err) = std::fs::remove_file(path) {
        eprintln!("could not remove the bench database: {err}");
    }
}

#[divan::bench(args = [20, 200, 2000], sample_count = 50)]
fn postgres_save(bencher: Bencher<'_, '_>, len: usize) {
    with_postgres(|store| save(bencher, store, len));
}

#[divan::bench(args = [20, 200, 2000], sample_count = 50)]
fn postgres_read(bencher: Bencher<'_, '_>, len: usize) {
    with_postgres(|store| read(bencher, store, len));
}

#[divan::bench(args = [20, 200, 2000], sample_count = 50)]
fn sqlite_save(bencher: Bencher<'_, '_>, len: usize) {
    with_sqlite(|store| save(bencher, store, len));
}

#[divan::bench(args = [20, 200, 2000], sample_count = 50)]
fn sqlite_read(bencher: Bencher<'_, '_>, len: usize) {
    with_sqlite(|store| read(bencher, store, len));
}
