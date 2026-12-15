use ledger_store::open;
pub fn import(db: &str, csv: &str) -> Result<(), Box<dyn std::error::Error>> {
 let c = open(db)?;
 for row in std::fs::read_to_string(csv)?.lines().skip(1) {
  let (payee, cents) = row.split_once(',').ok_or("invalid row")?;
  let cents: i64 = cents.parse()?;
  c.execute("INSERT INTO entries(payee,cents,detail) VALUES (?1,?2,json_object('cents',?2))", (payee,cents))?;
 }
 Ok(())
}
