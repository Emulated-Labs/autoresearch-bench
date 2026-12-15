import { build } from "esbuild";
import { recorder } from "@tracelit/sdk-node";
import { Recorder } from "@tracelit/core";

async function main(argv: string[]) {
  if (argv[0] === "bundle") await build({ entryPoints: [argv[1]], bundle: true, outfile: argv[2] });
  else console.log(recorder instanceof Recorder ? "tracelit ready" : "broken");
}
main(process.argv.slice(2));
