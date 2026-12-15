//! Deterministic simulated diagnostic source.
pub struct Simulator { next: u16, pub collector: diag_host::Collector }
impl Default for Simulator { fn default() -> Self { Self { next: 1, collector: Default::default() } } }
impl Simulator {
    pub fn step(&mut self, payload: &[u8]) -> bool {
        let id = self.next; self.next = self.next.wrapping_add(1);
        match diag_host::Collector::make_frame(id, payload) { Ok(frame) => self.collector.ingest(&frame), Err(_) => false }
    }
    pub fn replay(&mut self, frame: &[u8]) -> bool { diag_runtime::dispatch(frame, |_, _| {}) && self.collector.ingest(frame) }
}
