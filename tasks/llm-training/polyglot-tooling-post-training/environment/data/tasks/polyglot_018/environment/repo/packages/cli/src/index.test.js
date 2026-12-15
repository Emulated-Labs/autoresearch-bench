const { test, expect } = require('@jest/globals');
const cli = require('./index.cjs');
test('commonjs facade invokes the ESM compiler', async () => {
  expect((await cli.compile('mode=cli')).config).toEqual({ mode: 'cli' });
});
