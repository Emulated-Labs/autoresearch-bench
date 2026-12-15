import { Worker } from 'node:worker_threads';
export function startCompiler() { return new Worker(new URL('./worker.js', import.meta.url)); }
