#![no_std]
//! Allocation-free diagnostic dispatch.
fn split_frame(f: &[u8]) -> Option<(u16, &[u8])> {
    if f.len() < 4 || f.len() != f[2] as usize + 4 || f.iter().fold(0, |a,b| a ^ b) != 0 { return None; }
    Some((u16::from_le_bytes([f[0], f[1]]), &f[3..f.len()-1]))
}
/// Dispatch a diagnostic frame without allocating.
pub fn dispatch(frame: &[u8], mut sink: impl FnMut(u16, &[u8])) -> bool {
    if let Some((id, payload)) = split_frame(frame) { sink(id, payload); true } else { false }
}
