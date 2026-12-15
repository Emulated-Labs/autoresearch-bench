# Folio authoring workspace

Folio parses documents, renders HTML with installable themes, indexes text for search, and exposes preview and Node entry points. Run `npm install`, `npm test`, `npm run dev`, and `npm run consumer`, and `npm run packed -- theme-first` (or `renderer-first`). Packages are publishable independently. `consumer/` simulates a Node application resolving the public entry points.

The renderer must accept third-party themes without depending on a particular theme implementation. Theme implementations may expose a default renderer and preserve `normalizeTheme` as a public export. Shared theme primitives belong with the Theme contract. Existing declaration imports are part of the public API; types must remain available. The preview and indexer must retain their existing dependencies and behavior. Runtime imports determine runtime edges; declaration-only imports do not.
