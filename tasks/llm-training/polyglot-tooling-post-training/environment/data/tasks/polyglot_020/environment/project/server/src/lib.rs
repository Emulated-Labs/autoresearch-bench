use device_model::Device;
use device_sdk::Plugin;
use device_transport::DeviceTransport;
pub struct Server<T> { pub transport: T }
impl<T: DeviceTransport> Server<T> {
 pub fn update(&mut self, device: Device) -> Result<(), &'static str> { self.transport.publish(device) }
 pub fn dispatch(&self, plugin: &mut dyn Plugin) { for d in self.transport.snapshot() { plugin.on_device(&d); } }
}
#[cfg(test)] mod tests { use super::*; use device_transport::MemoryTransport; use device_sdk::OnlineCounter; #[test] fn dispatches() { let mut s=Server{transport:MemoryTransport::default()}; s.update(Device{id:"a".into(),sequence:1,online:true}).unwrap(); let mut p=OnlineCounter::default(); s.dispatch(&mut p); assert_eq!(p.online,1); } }
