import test from "node:test";
import assert from "node:assert";
import { Recorder } from "./index";
test("rejects bad ids", () => { assert.equal(new Recorder().record({ id: "nope", name: "x", ts: 1 }), false); });
