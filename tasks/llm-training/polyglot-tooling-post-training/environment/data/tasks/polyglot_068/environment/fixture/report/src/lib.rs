use ledger_store::open;
pub fn total(db: &str) -> Result<i64, Box<dyn std::error::Error>> {
 Ok(open(db)?.query_row("SELECT coalesce(sum(jsonb_extract(detail, '$.cents')),0) FROM entries", [], |r| r.get(0))?)
}
