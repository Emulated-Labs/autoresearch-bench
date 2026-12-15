use device_model::Device;
use device_sdk::Plugin;
pub fn tick(devices: &mut [Device], plugin: &mut dyn Plugin) { for d in devices { d.sequence += 1; plugin.on_device(d); } }
#[cfg(test)] mod tests { use super::*; use device_sdk::OnlineCounter; #[test] fn tick_increments() { let mut d=device_fixtures::devices(); let mut p=OnlineCounter::default(); tick(&mut d,&mut p); assert_eq!(d[0].sequence,2); assert_eq!(p.online,1); } }
