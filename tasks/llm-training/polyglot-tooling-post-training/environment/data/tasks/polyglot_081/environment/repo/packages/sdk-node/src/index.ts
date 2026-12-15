import { Recorder } from "@tracelit/core";

export function watchConfig(file: string, onChange: () => void): () => void {
  let close = () => {};
  try {
    // chokidar is an optional dependency; fall back to no-op watching
    const chokidar = require("chokidar");
    const w = chokidar.watch(file);
    w.on("change", onChange);
    close = () => w.close();
  } catch { /* optional */ }
  return close;
}
export const recorder = new Recorder();
