import { test, expect } from '@jest/globals';
import { parse } from './index.js';
test('parser reports the physical line', () => {
  expect(() => parse('# skip\ninvalid')).toThrow('line 2: expected key=value');
});
