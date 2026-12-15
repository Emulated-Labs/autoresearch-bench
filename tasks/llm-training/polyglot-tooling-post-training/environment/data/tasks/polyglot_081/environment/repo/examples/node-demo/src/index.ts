import { watchConfig } from "@tracelit/sdk-node";
import { middleware } from "@tracelit/adapter-http";
watchConfig("tracelit.json", () => console.log("reload"));
export { middleware };
