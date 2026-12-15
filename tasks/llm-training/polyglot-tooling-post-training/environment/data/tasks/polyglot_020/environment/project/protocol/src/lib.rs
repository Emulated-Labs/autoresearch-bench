use device_model::Device;
pub fn is_newer(a: &Device, b: &Device) -> bool { a.id == b.id && a.sequence > b.sequence }
#[cfg(test)] mod tests { use super::*; #[test] fn compares_only_same_device() { let a=Device{id:"a".into(),sequence:2,online:true}; let mut b=a.clone(); b.sequence=1; assert!(is_newer(&a,&b)); b.id="b".into(); assert!(!is_newer(&a,&b)); } }
