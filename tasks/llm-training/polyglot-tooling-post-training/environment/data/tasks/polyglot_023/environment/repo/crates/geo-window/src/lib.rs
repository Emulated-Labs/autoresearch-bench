//! Native window backend capability probe.
#[link(name = "X11")]
extern "C" { fn XInitThreads() -> i32; }
pub fn initialize() -> bool { unsafe { XInitThreads() != 0 } }
