/** @jest-environment jsdom */
import { test, expect } from '@jest/globals';
import { render } from './index.js';
test('renders into the supplied node', () => {
  const target = document.createElement('div');
  const result = render('name=browser', target);
  expect(target.textContent).toBe('{"name":"browser"}');
  expect(result.lines).toEqual([1]);
});
