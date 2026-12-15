fn main() -> Result<(), Box<dyn std::error::Error>> {
 let a: Vec<String> = std::env::args().collect();
 match a.get(1).map(String::as_str) {
  Some("migrate") => ledger_migrate::migrate(&a[2])?,
  Some("import") => ledger_import_csv::import(&a[2], &a[3])?,
  Some("report") => println!("{{\"total_cents\":{}}}", ledger_report::total(&a[2])?),
  Some("doctor") => println!("{}", ledger_store::open(&a[2])?.query_row("select sqlite_version()", [], |r| r.get::<_,String>(0))?),
  _ => return Err("usage: ledger-cli migrate|import|report|doctor database [csv]".into()),
 } Ok(())
}
