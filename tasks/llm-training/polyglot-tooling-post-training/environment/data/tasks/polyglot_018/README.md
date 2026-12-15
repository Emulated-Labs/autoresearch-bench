# Mixed-module test migration

The workspace compiles line-oriented configuration through a parser, variable resolver and ordered plugins. Its tests span ESM modules, a CommonJS facade, a worker, browser rendering, and a snapshot. The requested matrix records the outcome of each case under the existing and translated runners. A translation must preserve the browser environment and snapshot behavior while keeping the packages separate.
