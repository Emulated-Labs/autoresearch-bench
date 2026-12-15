import { useEffect } from "react";
import { createBrowserSdk } from "@tracelit/sdk-browser";
export function useTracking(endpoint: string, name: string) {
  useEffect(() => { createBrowserSdk(endpoint).track(name); }, [endpoint, name]);
}
