import { parse } from '../../parser/src/index.js';
import { resolve } from '../../resolver/src/index.js';
export function compile(source, options = {}) {
  const records = parse(source);
  let config = resolve(records, options.variables);
  const applied = [];
  for (const plugin of options.plugins || []) {
    if (!plugin || typeof plugin.apply !== 'function') throw new TypeError('invalid plugin');
    config = plugin.apply(config);
    applied.push(plugin.name);
  }
  return { config, applied, lines: records.map(x => x.line) };
}
