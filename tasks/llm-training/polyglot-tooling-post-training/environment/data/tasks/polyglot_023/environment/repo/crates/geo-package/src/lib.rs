//! Package-facing API inventory.
pub fn service_distance(a: geo_sdk::Point, b: geo_sdk::Point) -> f64 { geo_service::distance(a,b) }
