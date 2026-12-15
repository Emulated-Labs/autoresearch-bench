pub fn version() -> &'static str { toolkit_core::version() }
#[cfg(test)] mod tests { #[test] fn adapters() { assert_eq!(toolkit_tls::capability(), "tls"); assert_eq!(toolkit_db::capability(), "db"); assert_eq!(toolkit_sdk::capability(), "json"); } }
