const assert = require('assert');
const {run} = require('@review/plugin');
assert.deepStrictEqual(run({paths:{'/old':{}}},{paths:{}}),[{path:'/old',severity:'breaking'}]);
