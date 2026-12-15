use sqlx::{Connection, Executor, sqlite::{SqliteConnection, SqliteConnectOptions}};
use std::str::FromStr;
pub fn migrate(path: &str) -> Result<(), Box<dyn std::error::Error>> {
    tokio::runtime::Runtime::new()?.block_on(async {
        let opts = SqliteConnectOptions::from_str(path)?.create_if_missing(true);
        let mut conn = SqliteConnection::connect_with(&opts).await?;
        for sql in [include_str!("../migrations/001.sql"), include_str!("../migrations/002.sql"), include_str!("../migrations/003.sql"), include_str!("../migrations/004.sql"), include_str!("../migrations/005.sql"), include_str!("../migrations/006.sql")] { conn.execute(sql).await?; }
        Ok(())
    })
}
