use device_model::Device;
pub trait Plugin { fn on_device(&mut self, device: &Device); }
#[derive(Default)]
pub struct OnlineCounter { pub online: usize }
impl Plugin for OnlineCounter { fn on_device(&mut self, d: &Device) { if d.online { self.online += 1; } } }
#[cfg(test)] mod tests { use super::*; #[test] fn counts_online() { let mut p=OnlineCounter::default(); p.on_device(&Device{id:"a".into(),sequence:2,online:true}); assert_eq!(p.online,1); } }
