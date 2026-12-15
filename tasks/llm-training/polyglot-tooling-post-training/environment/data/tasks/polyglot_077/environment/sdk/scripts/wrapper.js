const fs = require('fs');
fs.writeFileSync('dist/index.js', fs.readFileSync('src/index.js'));
