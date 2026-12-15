import test from "node:test";
import assert from "node:assert";
import { EventSchema, encodeBatch } from "./index";
test("batch round trip", () => {
  const ev = EventSchema.parse({ id: "a", ts: 1, name: "x" });
  assert.equal(JSON.parse(encodeBatch([ev])).events.length, 1);
});
