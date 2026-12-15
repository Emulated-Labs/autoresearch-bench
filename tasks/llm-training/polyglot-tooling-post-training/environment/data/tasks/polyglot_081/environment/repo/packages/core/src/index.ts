import Ajv from "ajv";
import addFormats from "ajv-formats";
import { EventSchema, TelemetryEvent } from "@tracelit/protocol";

const ajv = new Ajv({ allErrors: true });
addFormats(ajv);
const check = ajv.compile({ type: "object", required: ["id", "name"], properties: { id: { type: "string", format: "uuid" } } });

export class Recorder {
  private buf: TelemetryEvent[] = [];
  record(raw: unknown): boolean {
    if (!check(raw)) return false;
    this.buf.push(EventSchema.parse(raw));
    return true;
  }
  drain(): TelemetryEvent[] { const b = this.buf; this.buf = []; return b; }
}
