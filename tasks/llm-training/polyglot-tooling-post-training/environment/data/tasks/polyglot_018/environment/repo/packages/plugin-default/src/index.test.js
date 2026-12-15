import { test, expect } from '@jest/globals';
import { defaults } from './index.js';
test('explicit values beat defaults', () => expect(defaults({ a: 1, b: 2 }).apply({ a: 0 })).toEqual({ a: 0, b: 2 }));
