//! A commit writes only the pages that have no WAL frame yet. A page that a
//! spill or a cache flush wrote is written again only if it changed after that.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use crate::common::{limbo_exec_rows, TempDatabase};
use crate::queued_io::QueuedIo;
use rusqlite::types::Value;
use turso_core::io::{FileId, FileSyncType};
use turso_core::storage::sqlite3_ondisk::WAL_FRAME_HEADER_SIZE;
use turso_core::{
    Buffer, Clock, Completion, ConnectOpts, Connection, Database, File, MemoryIO, OpenFlags,
    SessionRole, StepResult, IO,
};
use turso_sqlite::SqliteDialect;

/// Each row fills most of one page, so the rows are several times as large as
/// a cache of 200 pages.
const ROWS: i64 = 400;

#[test]
fn test_commit_does_not_write_spilled_pages_again() -> anyhow::Result<()> {
    let io = Arc::new(WalCountingIo::default());
    let db = Database::open_file(io.clone(), "spill-commit.db", Arc::new(SqliteDialect))?;
    let conn = db.connect(ConnectOpts::new(SessionRole::Superuser))?;
    conn.execute("PRAGMA cache_size = 200")?;
    conn.execute("PRAGMA wal_autocheckpoint = 0")?;
    conn.execute("CREATE TABLE t(id INTEGER PRIMARY KEY, v BLOB)")?;
    let written_before = io.written.load(Ordering::SeqCst);
    let read_before = io.read.load(Ordering::SeqCst);

    conn.execute(format!(
        "INSERT INTO t SELECT value, randomblob(3000) FROM generate_series(1, {ROWS})"
    ))?;

    let written = io.written.load(Ordering::SeqCst) - written_before;
    let read = io.read.load(Ordering::SeqCst) - read_before;
    let page_count = limbo_exec_rows(&conn, "PRAGMA page_count");
    let [Value::Integer(page_count)] = page_count[0][..] else {
        panic!("unexpected page count: {page_count:?}");
    };
    let frames_size = page_count as usize * (4096 + WAL_FRAME_HEADER_SIZE);
    assert!(
        written <= frames_size * 5 / 4,
        "the transaction wrote {written} bytes to the WAL for {frames_size} bytes of frames"
    );
    assert!(
        read <= frames_size / 4,
        "the transaction read {read} bytes from the WAL for {frames_size} bytes of frames"
    );
    Ok(())
}

#[test]
fn test_pages_changed_after_a_spill_are_committed() -> anyhow::Result<()> {
    let tmp_db = TempDatabase::new_empty();
    let conn = tmp_db.connect_limbo();
    create_rows(&conn)?;
    let reader = tmp_db.connect_limbo();

    conn.execute("BEGIN")?;
    conn.execute("UPDATE t SET tag = 'a'")?;
    conn.execute("UPDATE t SET tag = 'b'")?;
    assert_eq!(count_tag(&reader, "old"), ROWS);
    reader.execute("BEGIN")?;
    assert_eq!(count_tag(&reader, "old"), ROWS);
    conn.execute("COMMIT")?;
    assert_eq!(count_tag(&reader, "old"), ROWS);
    reader.execute("COMMIT")?;
    assert_eq!(count_tag(&reader, "b"), ROWS);

    check_recovery(&tmp_db, "b", ROWS)
}

#[test]
fn test_commit_after_every_page_was_written() -> anyhow::Result<()> {
    let tmp_db = TempDatabase::new_empty();
    let conn = tmp_db.connect_limbo();
    create_rows(&conn)?;

    conn.execute("BEGIN")?;
    conn.execute("UPDATE t SET tag = 'new'")?;
    flush(&tmp_db, &conn)?;
    let frames = conn.wal_state()?.max_frame;
    conn.execute("COMMIT")?;
    assert_eq!(
        conn.wal_state()?.max_frame,
        frames + 1,
        "only the commit frame is left to write"
    );

    check_recovery(&tmp_db, "new", ROWS)
}

#[test]
fn test_rollback_to_savepoint_after_spills() -> anyhow::Result<()> {
    let tmp_db = TempDatabase::new_empty();
    let conn = tmp_db.connect_limbo();
    create_rows(&conn)?;

    conn.execute("BEGIN")?;
    conn.execute("UPDATE t SET tag = 'kept'")?;
    conn.execute("SAVEPOINT sp")?;
    conn.execute("UPDATE t SET tag = 'undone'")?;
    conn.execute(format!(
        "INSERT INTO t SELECT value + {ROWS}, 'undone', randomblob(3000)
         FROM generate_series(1, {ROWS})"
    ))?;
    conn.execute("ROLLBACK TO sp")?;
    // A statement that fails after it spilled pages.
    conn.execute(format!(
        "UPDATE t SET tag = CASE WHEN id < {ROWS} THEN 'failed' END"
    ))
    .expect_err("tag is NOT NULL");
    assert_eq!(count_tag(&conn, "kept"), ROWS);
    // A cache flush after the savepoint writes frames that the rollback
    // removes, for pages that have no other copy.
    conn.execute("UPDATE t SET tag = 'flushed'")?;
    conn.execute("SAVEPOINT flush_sp")?;
    flush(&tmp_db, &conn)?;
    conn.execute("ROLLBACK TO flush_sp")?;
    conn.execute("COMMIT")?;

    check_recovery(&tmp_db, "flushed", ROWS)
}

#[test]
fn test_full_rollback_after_spills() -> anyhow::Result<()> {
    let tmp_db = TempDatabase::new_empty();
    let conn = tmp_db.connect_limbo();
    create_rows(&conn)?;

    conn.execute("BEGIN")?;
    conn.execute("UPDATE t SET tag = 'undone'")?;
    flush(&tmp_db, &conn)?;
    conn.execute("ROLLBACK")?;
    assert_eq!(count_tag(&conn, "old"), ROWS);
    conn.execute("UPDATE t SET tag = 'new' WHERE id = 1")?;

    check_recovery(&tmp_db, "old", ROWS - 1)
}

#[test]
fn test_cache_flush_during_a_suspended_insert_with_overflow() -> anyhow::Result<()> {
    check_flush_during_statement(
        "flush-insert.db",
        "INSERT INTO t VALUES (600, zeroblob(20000))",
        "SELECT count(*) FROM t WHERE length(v) = 20000 AND id = 600",
        1,
    )
}

#[test]
fn test_cache_flush_during_a_suspended_delete() -> anyhow::Result<()> {
    check_flush_during_statement(
        "flush-delete.db",
        "DELETE FROM t WHERE id = 500",
        "SELECT count(*) FROM t WHERE id = 500",
        0,
    )
}

#[test]
fn test_cache_flush_during_a_suspended_balance() -> anyhow::Result<()> {
    check_flush_during_statement(
        "flush-balance.db",
        "INSERT INTO t SELECT value, zeroblob(1000) FROM generate_series(21, 60)",
        "SELECT count(*) FROM t WHERE id <= 60",
        60,
    )
}

#[test]
fn test_wal_insert_end_does_not_commit_raw_frames_without_a_commit_frame() -> anyhow::Result<()> {
    let tmp_db = TempDatabase::new_empty();
    let conn = tmp_db.connect_limbo();
    conn.execute("PRAGMA wal_autocheckpoint = 0")?;
    conn.execute("CREATE TABLE t(x)")?;
    let committed = conn.wal_state()?.max_frame;
    let mut frame = vec![0u8; WAL_FRAME_HEADER_SIZE + 4096];
    conn.wal_get_frame(committed, &mut frame)?;
    // A database size of zero: not a commit frame.
    frame[4..8].fill(0);

    conn.wal_insert_begin()?;
    conn.wal_insert_frame(committed + 1, &frame)?;
    conn.wal_insert_end(true)?;

    let reader = tmp_db.connect_limbo();
    limbo_exec_rows(&reader, "SELECT count(*) FROM t");
    assert_eq!(reader.wal_state()?.max_frame, committed);
    Ok(())
}

/// Runs `sql` in a transaction and flushes the cache each time the statement
/// waits for IO, then commits and checks a reopened database.
/// `path` must differ between tests: a process shares a database by its path.
fn check_flush_during_statement(
    path: &str,
    sql: &str,
    check: &str,
    expected: i64,
) -> anyhow::Result<()> {
    let io = Arc::new(QueuedIo::new());
    let open = || -> anyhow::Result<Arc<Connection>> {
        let db = Database::open_file(io.clone(), path, Arc::new(SqliteDialect))?;
        Ok(db.connect(ConnectOpts::new(SessionRole::Superuser))?)
    };
    let setup = open()?;
    setup.execute("CREATE TABLE t(id INTEGER PRIMARY KEY, v BLOB)")?;
    setup.execute("INSERT INTO t SELECT value, zeroblob(1000) FROM generate_series(1, 20)")?;
    setup.execute("INSERT INTO t VALUES (500, zeroblob(20000))")?;
    // A large freelist, so that a new page is taken from a page that must be
    // read first.
    setup.execute("INSERT INTO t VALUES (1000, zeroblob(200000))")?;
    setup.execute("DELETE FROM t WHERE id = 1000")?;

    // A new connection has an empty cache, so the statement waits for reads.
    let conn = open()?;
    conn.execute("BEGIN")?;
    let mut statement = conn.prepare(sql)?;
    let mut waits = 0;
    loop {
        match statement.step()? {
            StepResult::IO => {
                waits += 1;
                for completion in conn.cacheflush()? {
                    io.wait_for_completion(completion)?;
                }
                io.step()?;
            }
            StepResult::Yield => {}
            StepResult::Done => break,
            other => panic!("unexpected step result: {other:?}"),
        }
    }
    assert!(waits > 0, "the statement must wait for IO");
    drop(statement);
    conn.execute("COMMIT")?;
    drop(conn);
    drop(setup);

    let reopened = open()?;
    assert_eq!(
        limbo_exec_rows(&reopened, "PRAGMA integrity_check"),
        vec![vec![Value::Text("ok".to_string())]]
    );
    assert_eq!(
        limbo_exec_rows(&reopened, check),
        vec![vec![Value::Integer(expected)]]
    );
    Ok(())
}

fn create_rows(conn: &Arc<Connection>) -> anyhow::Result<()> {
    conn.execute("PRAGMA cache_size = 200")?;
    conn.execute("PRAGMA wal_autocheckpoint = 0")?;
    conn.execute("CREATE TABLE t(id INTEGER PRIMARY KEY, tag TEXT NOT NULL, v BLOB)")?;
    conn.execute(format!(
        "INSERT INTO t SELECT value, 'old', randomblob(3000) FROM generate_series(1, {ROWS})"
    ))?;
    Ok(())
}

fn flush(tmp_db: &TempDatabase, conn: &Arc<Connection>) -> anyhow::Result<()> {
    for completion in conn.cacheflush()? {
        tmp_db.io.wait_for_completion(completion)?;
    }
    Ok(())
}

fn count_tag(conn: &Arc<Connection>, tag: &str) -> i64 {
    let rows = limbo_exec_rows(conn, &format!("SELECT count(*) FROM t WHERE tag = '{tag}'"));
    let [Value::Integer(count)] = rows[0][..] else {
        panic!("unexpected count: {rows:?}");
    };
    count
}

/// Opens a copy of the database file and the WAL, as after a crash before a
/// checkpoint, with SQLite, which accepts only frames with a valid checksum
/// chain.
fn check_recovery(tmp_db: &TempDatabase, tag: &str, count: i64) -> anyhow::Result<()> {
    let dir = tempfile::TempDir::new()?;
    let copy = dir.path().join("copy.db");
    std::fs::copy(&tmp_db.path, &copy)?;
    std::fs::copy(
        format!("{}-wal", tmp_db.path.display()),
        dir.path().join("copy.db-wal"),
    )?;
    let sqlite = rusqlite::Connection::open(&copy)?;
    let integrity: String = sqlite.query_row("PRAGMA integrity_check", (), |r| r.get(0))?;
    assert_eq!(integrity, "ok");
    let rows: i64 = sqlite.query_row("SELECT count(*) FROM t", (), |r| r.get(0))?;
    assert_eq!(rows, ROWS);
    let tagged: i64 =
        sqlite.query_row("SELECT count(*) FROM t WHERE tag = ?1", [tag], |r| r.get(0))?;
    assert_eq!(tagged, count);
    Ok(())
}

/// Memory IO that counts the bytes read from and written to WAL files.
#[derive(Default)]
struct WalCountingIo {
    inner: MemoryIO,
    read: Arc<AtomicUsize>,
    written: Arc<AtomicUsize>,
}

#[turso_macros::delegate(to = self.inner)]
impl Clock for WalCountingIo {}

impl IO for WalCountingIo {
    fn open_file(
        &self,
        path: &str,
        flags: OpenFlags,
        direct: bool,
    ) -> turso_core::Result<Arc<dyn File>> {
        let inner = self.inner.open_file(path, flags, direct)?;
        if !path.ends_with("-wal") {
            return Ok(inner);
        }
        Ok(Arc::new(WalCountingFile {
            inner,
            read: self.read.clone(),
            written: self.written.clone(),
        }))
    }

    fn remove_file(&self, path: &str) -> turso_core::Result<()> {
        self.inner.remove_file(path)
    }

    fn step(&self) -> turso_core::Result<()> {
        self.inner.step()
    }

    fn drain_completions(&self, completions: &[Completion]) -> turso_core::Result<()> {
        self.inner.drain_completions(completions)
    }

    fn cancel(&self, completions: &[Completion]) -> turso_core::Result<()> {
        self.inner.cancel(completions)
    }

    fn file_id(&self, path: &str) -> turso_core::Result<FileId> {
        self.inner.file_id(path)
    }
}

struct WalCountingFile {
    inner: Arc<dyn File>,
    read: Arc<AtomicUsize>,
    written: Arc<AtomicUsize>,
}

impl File for WalCountingFile {
    fn lock_file(&self, exclusive: bool) -> turso_core::Result<()> {
        self.inner.lock_file(exclusive)
    }

    fn unlock_file(&self) -> turso_core::Result<()> {
        self.inner.unlock_file()
    }

    fn pread(&self, pos: u64, c: Completion) -> turso_core::Result<Completion> {
        self.read
            .fetch_add(c.as_read().buf().len(), Ordering::SeqCst);
        self.inner.pread(pos, c)
    }

    fn pwrite(
        &self,
        pos: u64,
        buffer: Arc<Buffer>,
        c: Completion,
    ) -> turso_core::Result<Completion> {
        self.written.fetch_add(buffer.len(), Ordering::SeqCst);
        self.inner.pwrite(pos, buffer, c)
    }

    fn sync(&self, c: Completion, sync_type: FileSyncType) -> turso_core::Result<Completion> {
        self.inner.sync(c, sync_type)
    }

    fn size(&self) -> turso_core::Result<u64> {
        self.inner.size()
    }

    fn truncate(&self, len: u64, c: Completion) -> turso_core::Result<Completion> {
        self.inner.truncate(len, c)
    }
}
