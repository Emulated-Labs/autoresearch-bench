import { test, expect } from '@jest/globals';
import { compile } from './index.js';
test('tracks non-comment source lines and expands variables', () => {
  expect(compile('# sample\nname=${who}\n\nmode=safe', { variables: { who: 'worker' } })).toEqual({ config: { name: 'worker', mode: 'safe' }, applied: [], lines: [2, 4] });
});
test('reports missing variables', () => {
  expect(() => compile('name=${missing}')).toThrow('missing variable: missing');
});
