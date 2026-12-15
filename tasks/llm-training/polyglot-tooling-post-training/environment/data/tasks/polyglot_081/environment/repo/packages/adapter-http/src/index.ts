import Ajv from "ajv";
import addFormats from "ajv-formats";
import { recorder } from "@tracelit/sdk-node";
import { ADAPTER_META } from "./gen/meta";

const ajv = addFormats(new Ajv());
const ok = ajv.compile({ type: "object", properties: { ua: { type: "string" } } });
export function middleware(req: { headers: Record<string, string> }, _res: unknown, next: () => void) {
  if (ok({ ua: req.headers["user-agent"] })) recorder.record({ id: crypto.randomUUID(), ts: Date.now(), name: ADAPTER_META.event });
  next();
}
