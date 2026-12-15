mod schema;
#[no_mangle]
pub extern "C" fn schema_id_len() -> usize { schema::ID.len() }
