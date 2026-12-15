//! Marker derive for SDK extension types.
extern crate proc_macro;
use proc_macro::TokenStream;
#[proc_macro_derive(GeoExtension)]
pub fn geo_extension(_input: TokenStream) -> TokenStream { TokenStream::new() }
