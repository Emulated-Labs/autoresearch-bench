pub use rusqlite;
pub fn open(path: &str) -> rusqlite::Result<rusqlite::Connection> { rusqlite::Connection::open(path) }
