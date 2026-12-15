import { compile } from '../../core/src/index.js';
export function render(source, target, options) {
  const result = compile(source, options);
  target.textContent = JSON.stringify(result.config);
  return result;
}
