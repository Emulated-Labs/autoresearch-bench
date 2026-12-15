import assert from 'node:assert/strict';
import { parse } from '@folio/parser';
import { index } from '@folio/indexer';
assert.equal(parse('# Hello\nWorld').title, 'Hello');
assert.deepEqual(index('# Hello\nWorld').terms,['world']);
console.log('unit checks passed');
