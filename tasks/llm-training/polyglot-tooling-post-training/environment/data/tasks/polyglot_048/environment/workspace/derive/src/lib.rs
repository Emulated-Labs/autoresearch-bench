extern crate proc_macro;
use proc_macro::TokenStream;
#[proc_macro_derive(Plugin)]
pub fn plugin(_: TokenStream) -> TokenStream { TokenStream::new() }
