import { EventSchema } from "@tracelit/protocol";
import { ROUTES } from "./gen/api";
export async function send(base: string, ev: unknown) {
  const body = EventSchema.parse(ev);
  return fetch(base + ROUTES.ingest, { method: "POST", body: JSON.stringify(body) });
}
