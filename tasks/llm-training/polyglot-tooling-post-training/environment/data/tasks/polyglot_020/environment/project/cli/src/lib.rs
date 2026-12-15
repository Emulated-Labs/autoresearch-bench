use device_model::Device;
use device_transport::DeviceTransport;
pub fn format_devices(t: &impl DeviceTransport) -> String { t.snapshot().iter().map(format_device).collect::<Vec<_>>().join("\n") }
fn format_device(d: &Device) -> String { format!("{}\t{}\t{}",d.id,d.sequence,if d.online {"online"} else {"offline"}) }
#[cfg(test)] mod tests { use super::*; use device_transport::MemoryTransport; #[test] fn listing() { let mut t=MemoryTransport::default(); t.publish(Device{id:"unit".into(),sequence:1,online:true}).unwrap(); assert_eq!(format_devices(&t),"unit\t1\tonline"); } }
