pub fn version() -> &'static str { toolkit_core::version() }
#[cfg(test)] mod tests { #[test] fn trace() { assert_eq!(toolkit_core::trace(), "trace"); } }
