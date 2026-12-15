import { compile } from '../../core/src/index.js';
import { defaults } from '../../plugin-default/src/index.js';
import { environment } from '../../plugin-env/src/index.js';
export function build(source, env, variables) {
  return compile(source, { variables, plugins: [defaults({ mode: 'safe' }), environment(env)] });
}
