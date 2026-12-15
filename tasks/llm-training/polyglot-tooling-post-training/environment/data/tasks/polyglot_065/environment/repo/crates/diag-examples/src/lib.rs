//! Small end-to-end example using the device adapter and simulator.
#[derive(Default)]
pub struct Loopback { pub frames: Vec<Vec<u8>> }
impl diag_device::Transport for Loopback {
    type Error = core::convert::Infallible;
    fn send(&mut self, bytes: &[u8]) -> Result<(), Self::Error> { self.frames.push(bytes.to_vec()); Ok(()) }
}
pub fn demo() -> bool {
    let mut device = diag_device::Device { transport: Loopback::default() }; let mut buf = [0; 32];
    if device.report(7, b"ready", &mut buf).is_err() { return false; }
    let mut sim = diag_sim::Simulator::default(); sim.replay(&device.transport.frames[0])
}
