use proc_macro::TokenStream;
const TEMPLATE: &str = include_str!("../../templates/render.rs");
#[proc_macro]
pub fn reef(_input: TokenStream) -> TokenStream { TEMPLATE.parse().unwrap() }
