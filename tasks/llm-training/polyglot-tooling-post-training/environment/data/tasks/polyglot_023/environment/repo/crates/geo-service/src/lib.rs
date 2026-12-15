//! Service-side coordinate request processing.
pub fn distance(a: geo_sdk::Point, b: geo_sdk::Point) -> f64 { a.distance(b) }
#[cfg(test)] mod tests { #[test] fn service_distance() { let p=geo_sdk::Point{x:0.,y:0.}; assert_eq!(super::distance(p,p),0.); } }
