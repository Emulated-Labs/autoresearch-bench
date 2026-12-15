const assert = require('assert');
const {render} = require('./index');
assert(render({paths:{'/old':{}}},{paths:{}}).includes('breaking: /old'));
