use device_model::Device;
use std::collections::BTreeMap;

pub trait DeviceTransport {
    fn snapshot(&self) -> Vec<Device>;
    fn publish(&mut self, device: Device) -> Result<(), &'static str>;
}
#[derive(Default)]
pub struct MemoryTransport { devices: BTreeMap<String, Device> }
impl DeviceTransport for MemoryTransport {
    fn snapshot(&self) -> Vec<Device> { self.devices.values().cloned().collect() }
    fn publish(&mut self, device: Device) -> Result<(), &'static str> {
        if device.id.is_empty() { return Err("empty device id"); }
        if self.devices.get(&device.id).map_or(false, |old| old.sequence >= device.sequence) { return Err("stale sequence"); }
        self.devices.insert(device.id.clone(), device); Ok(())
    }
}
#[cfg(test)] mod tests {
    use super::*;
    #[test] fn rejects_stale() { let mut t=MemoryTransport::default(); let d=Device{id:"pump".into(), sequence:1, online:true}; assert!(t.publish(d.clone()).is_ok()); assert!(t.publish(d).is_err()); }
}
