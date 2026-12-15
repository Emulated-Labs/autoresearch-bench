pub fn version() -> &'static str { toolkit_core::version() }
pub fn adapters() -> String { format!("{}:{}:{}", toolkit_tls::capability(), toolkit_db::capability(), toolkit_sdk::capability()) }
