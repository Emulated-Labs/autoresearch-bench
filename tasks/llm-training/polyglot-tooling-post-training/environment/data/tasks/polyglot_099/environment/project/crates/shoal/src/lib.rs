pub fn parse(line: &str) -> Option<(String, i64)> {
    let (name, value) = line.split_once('=')?;
    Some((name.trim().to_ascii_lowercase(), value.trim().parse().ok()?))
}
