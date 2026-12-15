pub fn version() -> &'static str { "1" }
#[cfg(feature="tls")]
pub fn tls() -> &'static str { "tls" }
#[cfg(feature="db")]
pub fn db() -> &'static str { "db" }
#[cfg(feature="json")]
pub fn json() -> &'static str { "json" }
#[cfg(feature="trace")]
pub fn trace() -> &'static str { "trace" }
