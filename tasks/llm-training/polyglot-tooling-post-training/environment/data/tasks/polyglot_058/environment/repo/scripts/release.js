// Copies the package build into a release staging tree.
const fs = require('fs'), path = require('path');
const out = path.resolve('stage'); fs.rmSync(out,{recursive:true,force:true});
for (const n of fs.readdirSync('packages').sort()) {
  const src = path.join('packages', n), dst = path.join(out,n);
  fs.mkdirSync(path.join(dst,'dist'),{recursive:true});
  fs.copyFileSync(path.join(src,'package.json'),path.join(dst,'package.json'));
  for (const file of fs.readdirSync(path.join(src,'src'))) {
    const data = fs.readFileSync(path.join(src,'src',file));
    fs.writeFileSync(path.join(dst,'dist',file),data,{mode:0o644});
  }
}
