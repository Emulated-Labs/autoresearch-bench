//! Small deterministic workloads for local timing.
pub fn polyline_length(points: &[geo_sdk::Point]) -> f64 { points.windows(2).map(|p| p[0].distance(p[1])).sum() }
