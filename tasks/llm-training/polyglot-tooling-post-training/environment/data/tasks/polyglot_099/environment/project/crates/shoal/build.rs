use std::{env,fs,path::{Path,PathBuf}};
fn visit(path: &Path, rows: &mut Vec<(String,String,String)>) {
    let text=fs::read_to_string(path).unwrap();
    println!("cargo:rerun-if-changed={}",path.display());
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') {continue}
        if let Some(p)=line.strip_prefix("@ ") {visit(&path.parent().unwrap().join(p),rows); continue}
        let (input, expected)=line.split_once('|').unwrap();
        rows.push((path.file_name().unwrap().to_string_lossy().into_owned(),input.into(),expected.into()));
    }
}
fn main() {
    let root=PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("../../corpus/index.txt");
    let mut rows=Vec::new(); visit(&root,&mut rows);
    let mut out=String::from("const CASES: &[(&str,&str,&str)] = &[\n");
    for (s,i,e) in rows {out.push_str(&format!("({:?},{:?},{:?}),\n",s,i,e));}
    out.push_str("];\n");
    fs::write(PathBuf::from(env::var("OUT_DIR").unwrap()).join("cases.rs"),out).unwrap();
}
