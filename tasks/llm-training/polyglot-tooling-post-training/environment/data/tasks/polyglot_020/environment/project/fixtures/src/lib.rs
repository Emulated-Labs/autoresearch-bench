use device_model::Device;
pub fn devices() -> Vec<Device> { vec![Device{id:"pump-1".into(),sequence:1,online:true},Device{id:"valve-2".into(),sequence:3,online:false}] }
#[cfg(test)] mod tests { use super::*; #[test] fn sequences() { let d=devices(); assert!(device_protocol::is_newer(&Device{sequence:2,..d[0].clone()},&d[0])); } }
