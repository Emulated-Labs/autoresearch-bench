fn main() {
    assert_eq!(toolkit_core::tls(), "tls");
    assert_eq!(toolkit_core::db(), "db");
    assert_eq!(toolkit_core::json(), "json");
}
