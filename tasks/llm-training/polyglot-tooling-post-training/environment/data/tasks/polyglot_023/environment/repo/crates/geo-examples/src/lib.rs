//! Shared utilities for demonstrations.
pub fn projected_origin() -> (i32,i32) { geo_render::project(geo_sdk::Point{x:0.,y:0.}, 1.) }
