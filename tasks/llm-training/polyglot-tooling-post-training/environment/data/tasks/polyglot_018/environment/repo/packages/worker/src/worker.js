import { parentPort } from 'node:worker_threads';
import { compile } from '../../core/src/index.js';
parentPort.on('message', ({ id, source, options }) => {
  try { parentPort.postMessage({ id, result: compile(source, options) }); }
  catch (e) { parentPort.postMessage({ id, error: e.message }); }
});
