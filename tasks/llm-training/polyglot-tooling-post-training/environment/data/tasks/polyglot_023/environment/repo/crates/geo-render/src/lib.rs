//! Viewport mapping and optional native display support.
use geo_geometry::Point;
pub fn project(p: Point, scale: f64) -> (i32, i32) { ((p.x * scale) as i32, (p.y * scale) as i32) }
#[cfg(feature="visual")]
pub fn initialize_display() -> bool { geo_window::initialize() }
