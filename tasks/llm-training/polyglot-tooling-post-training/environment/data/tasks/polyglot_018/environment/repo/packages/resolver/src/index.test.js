import { test, expect } from '@jest/globals';
import { resolve } from './index.js';
test('last duplicate definition wins', () => {
  expect(resolve([{ key: 'x', value: 'first' }, { key: 'x', value: '${y}' }], { y: 2 })).toEqual({ x: '2' });
});
