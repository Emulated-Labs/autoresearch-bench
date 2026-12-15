import { test, expect } from '@jest/globals';
import { build } from './index.js';
test('plugins apply in order', () => {
  expect(build('name=${who}\nmode=fast', { CFG_MODE: 'release' }, { who: 'Ada' })).toMatchSnapshot();
});
