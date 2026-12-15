//! Plugin interface for coordinate transforms.
use geo_geometry::Point;
pub use geo_derive::GeoExtension;
pub trait Transform { fn apply(&self, point: Point) -> Point; }
pub struct Translate { pub dx: f64, pub dy: f64 }
impl Transform for Translate { fn apply(&self, p: Point) -> Point { Point{x:p.x+self.dx, y:p.y+self.dy} } }
