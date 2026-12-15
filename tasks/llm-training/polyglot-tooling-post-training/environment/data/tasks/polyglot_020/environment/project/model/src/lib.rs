include!(concat!(env!("OUT_DIR"), "/device.rs"));
#[cfg(test)] mod tests { use super::*; use prost::Message; #[test] fn wire_roundtrip() { let d=Device{id:"meter".into(),sequence:42,online:true}; assert_eq!(Device::decode(d.encode_to_vec().as_slice()).unwrap(),d); } }
