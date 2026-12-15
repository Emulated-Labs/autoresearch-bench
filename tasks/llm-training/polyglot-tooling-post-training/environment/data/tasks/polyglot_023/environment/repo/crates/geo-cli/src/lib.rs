//! Formatting helpers shared by command-line tools.
pub fn point_text(p: geo_sdk::Point) -> String { geo_codec::encode(p) }
