//! Generate a compact Rust table from numeric event identifiers.
pub fn event_table(ids: &[u16]) -> String {
    let mut sorted = ids.to_vec(); sorted.sort_unstable(); sorted.dedup();
    let mut output = String::from("pub const EVENTS: &[u16] = &[");
    for id in sorted { output.push_str(&format!("{id},")); }
    output.push_str("];\n"); output
}
pub fn validate_frame(frame: &[u8]) -> bool { diag_wire::split_frame(frame).is_some() }
