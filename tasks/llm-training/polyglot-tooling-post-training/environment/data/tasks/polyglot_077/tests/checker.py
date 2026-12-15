import json, os, stat
EXPECTED = {'identity': '00737a629ebbe0427f3fcba59f9bb11a72e8e67aeac1e6d1ab7892c1485e7dde', 'producers': ['node scripts/schema.js', 'rustc --crate-type cdylib native/src/lib.rs -o dist/trace_rill.node', 'node scripts/types.js', 'node scripts/wrapper.js'], 'inputs': ['dist/schema.json', 'native/src/lib.rs', 'native/src/schema.rs', 'schema/events.json', 'scripts/schema.js', 'scripts/types.js', 'scripts/wrapper.js', 'src/index.js'], 'packed': ['dist/index.d.ts', 'dist/index.js', 'dist/schema.json', 'dist/trace_rill.node']}
try:
 p = "/app/answer.json"
 st = os.lstat(p)
 if not stat.S_ISREG(st.st_mode) or st.st_size > 65536: raise ValueError("invalid file")
 with open(p, encoding="utf-8") as f: data = json.load(f, object_pairs_hook=lambda pairs: dict(pairs) if len(dict(pairs)) == len(pairs) else (_ for _ in ()).throw(ValueError("duplicate")))
 if data != EXPECTED: raise ValueError("incorrect answer")
 open("/logs/verifier/reward.txt", "w").write("1\n")
 open("/logs/verifier/report.json", "w").write("{}\n")
except Exception as e:
 print("Answer rejected:", str(e))
