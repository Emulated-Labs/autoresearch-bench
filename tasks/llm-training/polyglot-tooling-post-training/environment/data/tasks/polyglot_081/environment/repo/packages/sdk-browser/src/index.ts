import { Recorder } from "@tracelit/core";
import { ENV_FLAGS } from "./gen/env";

export function createBrowserSdk(endpoint: string) {
  const rec = new Recorder();
  return {
    track(name: string) { rec.record({ id: crypto.randomUUID(), ts: Date.now(), name }); },
    async flush() { if (ENV_FLAGS.beacon) navigator.sendBeacon(endpoint, JSON.stringify(rec.drain())); },
  };
}
