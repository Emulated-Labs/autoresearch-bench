from pathlib import Path
r=Path('/build/ledgerline'); r.mkdir(parents=True)
graph={'amount':[], 'calendar':[], 'ledger':['amount','calendar'], 'rates':['amount'], 'valuation':['ledger','rates'], 'format':['amount'], 'render':['format','valuation'], 'audit':['ledger','valuation'], 'report':['audit','render'], 'ledger-cli':['report','calendar']}
public={'ledger':['amount'], 'rates':['amount'], 'valuation':['ledger'], 'format':['amount'], 'render':['format'], 'audit':['ledger'], 'report':['render']}
for name,deps in graph.items():
 p=r/'crates'/name; (p/'src').mkdir(parents=True)
 dep=''.join(f'{d} = {{ path = "../{d}" }}\n' for d in deps)
 if name=='render': dep+='unicode-width = "=0.1.14"\ncomfy-table = "=7.1.1"\n'
 (p/'Cargo.toml').write_text(f'[package]\nname = "{name}"\nversion = "0.1.0"\nedition = "2021"\n\n[dependencies]\n{dep}')
 (p/'src/lib.rs').write_text(''.join(f'pub use {d} as {d}_api;\n' for d in public.get(name,[]))+'pub fn marker() -> u32 { 1 }\n')
t=r/'tools/golden-render'; (t/'src').mkdir(parents=True)
(t/'Cargo.toml').write_text('[package]\nname = "golden-render"\nversion = "0.1.0"\nedition = "2021"\n\n[dependencies]\nunicode-width = "0.1.11"\ntextwrap = { version = "=0.16.0", default-features = false }\n\n[workspace]\n')
(t/'src/main.rs').write_text('use unicode_width::UnicodeWidthStr;\nfn main() { for s in std::env::args().skip(1) { println!("{}", s.width()); } }\n')
(r/'Cargo.toml').write_text('[workspace]\nresolver = "2"\nmembers = ["crates/*"]\nexclude = ["tools/golden-render"]\n')
