#![no_std]
//! Adapter for a device transport that can send byte slices.
pub trait Transport { type Error; fn send(&mut self, data: &[u8]) -> Result<(), Self::Error>; }
pub struct Device<T> { pub transport: T }
impl<T: Transport> Device<T> {
    pub fn report(&mut self, id: u16, payload: &[u8], buffer: &mut [u8]) -> Result<(), ReportError<T::Error>> {
        let n = diag_wire::encode(id, payload, buffer).map_err(|_| ReportError::Frame)?;
        self.transport.send(&buffer[..n]).map_err(ReportError::Transport)
    }
    pub fn receive(&mut self, bytes: &[u8], sink: impl FnMut(u16, &[u8])) -> bool { diag_runtime::dispatch(bytes, sink) }
}
#[derive(Debug)]
pub enum ReportError<E> { Frame, Transport(E) }
