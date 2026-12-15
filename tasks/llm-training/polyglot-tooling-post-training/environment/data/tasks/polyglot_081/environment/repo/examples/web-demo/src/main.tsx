import React from "react";
import { createRoot } from "react-dom/client";
import { useTracking } from "@tracelit/adapter-react";
function App() { useTracking("/ingest", "view"); return <h1>demo</h1>; }
createRoot(document.getElementById("root")!).render(<App />);
