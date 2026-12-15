//! Text encoding for points.
use geo_geometry::Point;
pub fn encode(p: Point) -> String { format!("{},{}", p.x, p.y) }
pub fn decode(s: &str) -> Option<Point> {
    let (x,y) = s.split_once(',')?;
    Some(Point { x: x.parse().ok()?, y: y.parse().ok()? })
}
#[cfg(test)] mod tests { #[test] fn roundtrip() {
    let p = geo_geometry::Point{x:1., y:2.}; assert_eq!(super::decode(&super::encode(p)),Some(p));
} }
