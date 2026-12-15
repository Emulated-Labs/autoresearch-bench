import { test, expect } from '@jest/globals';
import { environment } from './index.js';
test('only prefixed variables are imported', () => expect(environment({ CFG_MODE: 'prod', OTHER: 'ignored' }).apply({})).toEqual({ mode: 'prod' }));
