//! Prepare event metadata for a release bundle.
pub fn manifest(ids: &[u16]) -> String {
    let table = diag_build::event_table(ids);
    format!("# diagnostics bundle\nrecords={}\n{}", ids.len(), table)
}
pub fn count_records(collector: &diag_host::Collector) -> usize { collector.records().len() }
