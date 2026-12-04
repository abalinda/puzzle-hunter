//! SQLite progress store: which chunks of a puzzle's range are done (or partly done).

use rusqlite::{params, Connection, OptionalExtension};
use std::path::Path;

pub struct Db {
    conn: Connection,
}

pub struct Summary {
    pub chunk_bits: u32,
    pub finished: u64,
    pub partial: u64,
    pub keys: u128,
}

fn now() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs() as i64
}

impl Db {
    pub fn open(path: &Path) -> rusqlite::Result<Db> {
        let conn = Connection::open(path)?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             CREATE TABLE IF NOT EXISTS chunks (
                 puzzle     INTEGER NOT NULL,
                 chunk_bits INTEGER NOT NULL,
                 chunk_id   INTEGER NOT NULL,
                 done_keys  INTEGER NOT NULL,      -- keys scanned from the chunk start
                 finished   INTEGER NOT NULL,
                 updated_at INTEGER NOT NULL,
                 PRIMARY KEY (puzzle, chunk_bits, chunk_id)
             );
             CREATE TABLE IF NOT EXISTS stats (
                 puzzle  INTEGER PRIMARY KEY,
                 keys    INTEGER NOT NULL,
                 seconds REAL NOT NULL
             );
             CREATE TABLE IF NOT EXISTS found (
                 puzzle   INTEGER NOT NULL,
                 address  TEXT NOT NULL,
                 found_at INTEGER NOT NULL
             );",
        )?;
        Ok(Db { conn })
    }

    /// Chunks that were started but not finished (resume these first).
    pub fn unfinished(&self, puzzle: u32, bits: u32) -> rusqlite::Result<Vec<(u64, u128)>> {
        let mut st = self.conn.prepare(
            "SELECT chunk_id, done_keys FROM chunks
             WHERE puzzle=?1 AND chunk_bits=?2 AND finished=0 ORDER BY updated_at",
        )?;
        let rows = st.query_map(params![puzzle, bits], |r| {
            Ok((r.get::<_, i64>(0)? as u64, r.get::<_, i64>(1)? as u128))
        })?;
        rows.collect()
    }

    pub fn is_known(&self, puzzle: u32, bits: u32, chunk: u64) -> rusqlite::Result<bool> {
        self.conn
            .query_row(
                "SELECT 1 FROM chunks WHERE puzzle=?1 AND chunk_bits=?2 AND chunk_id=?3",
                params![puzzle, bits, chunk as i64],
                |_| Ok(()),
            )
            .optional()
            .map(|r| r.is_some())
    }

    pub fn checkpoint(&self, puzzle: u32, bits: u32, chunk: u64, done: u128, finished: bool) -> rusqlite::Result<()> {
        self.conn.execute(
            "INSERT INTO chunks (puzzle, chunk_bits, chunk_id, done_keys, finished, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(puzzle, chunk_bits, chunk_id) DO UPDATE SET
                 done_keys=excluded.done_keys, finished=excluded.finished, updated_at=excluded.updated_at",
            params![puzzle, bits, chunk as i64, done as i64, finished as i64, now()],
        )?;
        Ok(())
    }

    pub fn add_stats(&self, puzzle: u32, keys: u128, seconds: f64) -> rusqlite::Result<()> {
        self.conn.execute(
            "INSERT INTO stats (puzzle, keys, seconds) VALUES (?1, ?2, ?3)
             ON CONFLICT(puzzle) DO UPDATE SET keys=keys+excluded.keys, seconds=seconds+excluded.seconds",
            params![puzzle, keys as i64, seconds],
        )?;
        Ok(())
    }

    pub fn stats(&self, puzzle: u32) -> rusqlite::Result<(u128, f64)> {
        Ok(self
            .conn
            .query_row("SELECT keys, seconds FROM stats WHERE puzzle=?1", params![puzzle], |r| {
                Ok((r.get::<_, i64>(0)? as u128, r.get::<_, f64>(1)?))
            })
            .optional()?
            .unwrap_or((0, 0.0)))
    }

    pub fn record_found(&self, puzzle: u32, address: &str) -> rusqlite::Result<()> {
        self.conn.execute(
            "INSERT INTO found (puzzle, address, found_at) VALUES (?1, ?2, ?3)",
            params![puzzle, address, now()],
        )?;
        Ok(())
    }

    pub fn summaries(&self, puzzle: u32) -> rusqlite::Result<Vec<Summary>> {
        let mut st = self.conn.prepare(
            "SELECT chunk_bits, SUM(finished), SUM(1 - finished), SUM(done_keys)
             FROM chunks WHERE puzzle=?1 GROUP BY chunk_bits",
        )?;
        let rows = st.query_map(params![puzzle], |r| {
            Ok(Summary {
                chunk_bits: r.get::<_, i64>(0)? as u32,
                finished: r.get::<_, i64>(1)? as u64,
                partial: r.get::<_, i64>(2)? as u64,
                keys: r.get::<_, i64>(3)? as u128,
            })
        })?;
        rows.collect()
    }
}
