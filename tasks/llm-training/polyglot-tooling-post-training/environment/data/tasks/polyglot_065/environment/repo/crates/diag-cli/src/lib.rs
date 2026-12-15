//! Commands for inspecting simulated records.
pub fn simulate(count: usize) -> Vec<diag_host::Record> {
    let mut sim = diag_sim::Simulator::default();
    for n in 0..count { sim.step(&(n as u32).to_le_bytes()); }
    sim.collector.records().iter().map(|r| diag_host::Record { id: r.id, payload: r.payload.clone() }).collect()
}
