//! Primitive planar geometry in coordinate units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point { pub x: f64, pub y: f64 }
impl Point {
    pub fn distance(self, other: Self) -> f64 { (self.x - other.x).hypot(self.y - other.y) }
}
#[derive(Clone, Debug, PartialEq)]
pub struct Bounds { pub min: Point, pub max: Point }
impl Bounds {
    pub fn contains(&self, p: Point) -> bool {
        p.x >= self.min.x && p.x <= self.max.x && p.y >= self.min.y && p.y <= self.max.y
    }
}
#[cfg(test)] mod tests {
    use super::*;
    #[test] fn distances() { assert_eq!(Point{x:0.,y:0.}.distance(Point{x:3.,y:4.}), 5.); }
}
