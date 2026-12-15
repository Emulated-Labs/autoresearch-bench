//! Host-side collection of diagnostic records.
#[derive(Debug, PartialEq, Eq)]
pub struct Record { pub id: u16, pub payload: Vec<u8> }
#[derive(Default)]
pub struct Collector { records: Vec<Record>, rejected: usize }
impl Collector {
    pub fn ingest(&mut self, frame: &[u8]) -> bool {
        let accepted = diag_runtime::dispatch(frame, |id, payload| self.records.push(Record { id, payload: payload.to_vec() }));
        if !accepted { self.rejected += 1; } accepted
    }
    pub fn records(&self) -> &[Record] { &self.records }
    pub fn rejected(&self) -> usize { self.rejected }
    pub fn make_frame(id: u16, payload: &[u8]) -> Result<Vec<u8>, diag_wire::FrameError> {
        let mut buf = vec![0; payload.len() + 4]; let n = diag_wire::encode(id, payload, &mut buf)?; buf.truncate(n); Ok(buf)
    }
}
