import { test, expect } from '@jest/globals';
import { startCompiler } from './index.js';
test('worker returns a compile result', async () => {
  const worker = startCompiler();
  try {
    const reply = new Promise((resolve, reject) => { worker.once('message', resolve); worker.once('error', reject); });
    worker.postMessage({ id: 7, source: 'mode=worker' });
    expect(await reply).toEqual({ id: 7, result: { config: { mode: 'worker' }, applied: [], lines: [1] } });
  } finally { await worker.terminate(); }
});
