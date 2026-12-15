//! Derive a constant diagnostic type name for simple named structs and enums.
extern crate proc_macro;
use proc_macro::{TokenStream, TokenTree};
#[proc_macro_derive(Diagnostic)]
pub fn diagnostic(input: TokenStream) -> TokenStream {
    let mut take_name = false;
    for token in input {
        if let TokenTree::Ident(ident) = token {
            if take_name { return format!("impl {} {{ pub const DIAGNOSTIC_NAME: &'static str = stringify!({}); }}", ident, ident).parse().unwrap(); }
            take_name = ident.to_string() == "struct" || ident.to_string() == "enum";
        }
    }
    r#"compile_error!("Diagnostic requires a named struct or enum");"#.parse().unwrap()
}
