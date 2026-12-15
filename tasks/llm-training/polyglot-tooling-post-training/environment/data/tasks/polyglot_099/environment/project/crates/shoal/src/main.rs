include!(concat!(env!("OUT_DIR"), "/cases.rs"));
fn main() {
    for (source, line, expected) in CASES {
        let actual = shoal_parse::parse(line).map(|(n, v)| format!("{}:{}", n, v)).unwrap_or_else(|| "invalid".into());
        println!("{}\t{}\t{}", source, actual, actual == *expected);
    }
}
