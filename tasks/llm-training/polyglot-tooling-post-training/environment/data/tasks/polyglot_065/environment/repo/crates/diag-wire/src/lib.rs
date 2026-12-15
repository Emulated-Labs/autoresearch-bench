#![no_std]
//! Wire framing for small field diagnostics messages.
#[derive(Debug, PartialEq, Eq)]
pub enum FrameError { Short, Length, Checksum }
/// Frames contain a little-endian identifier, one-byte payload length and XOR checksum.
pub fn encode(id: u16, payload: &[u8], out: &mut [u8]) -> Result<usize, FrameError> {
    if payload.len() > 255 || out.len() < payload.len() + 4 { return Err(FrameError::Length); }
    let bytes = id.to_le_bytes(); out[0] = bytes[0]; out[1] = bytes[1]; out[2] = payload.len() as u8;
    out[3..3 + payload.len()].copy_from_slice(payload);
    let n = payload.len() + 3; out[n] = out[..n].iter().fold(0, |a, b| a ^ b); Ok(n + 1)
}
pub fn split_frame(frame: &[u8]) -> Option<(u16, &[u8])> {
    if frame.len() < 4 || frame.len() != frame[2] as usize + 4 || frame.iter().fold(0, |a,b| a ^ b) != 0 { return None; }
    Some((u16::from_le_bytes([frame[0],frame[1]]), &frame[3..frame.len()-1]))
}
