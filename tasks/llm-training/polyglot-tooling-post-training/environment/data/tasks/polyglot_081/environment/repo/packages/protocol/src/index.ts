import { z } from "zod";
export * from "./gen";

export const EventSchema = z.object({
  id: z.string(),
  ts: z.number().int(),
  name: z.string().min(1),
  attrs: z.record(z.unknown()).optional(),
});
export type TelemetryEvent = z.infer<typeof EventSchema>;

export function encodeBatch(events: TelemetryEvent[]): string {
  return JSON.stringify({ v: PROTOCOL_VERSION, events });
}
