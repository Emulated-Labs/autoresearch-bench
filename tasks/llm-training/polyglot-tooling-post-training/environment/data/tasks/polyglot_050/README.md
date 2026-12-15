# Folio package boundary

Folio's theme entry point reads the renderer during module initialization. The renderer's import of the theme helper closes a runtime cycle, so the result depends on which entry point native ESM loads first. Moving the helper implementation to the theme contract package and re-exporting it from the theme package preserves the API while removing the renderer's dependency on the theme implementation. The workspace plan records the resulting direct runtime edges and a deterministic dependency-first build order.
