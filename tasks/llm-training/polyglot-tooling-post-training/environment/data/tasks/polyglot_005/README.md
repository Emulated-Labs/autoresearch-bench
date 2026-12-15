# Client generation inventory

A service workspace generates TypeScript interfaces from a schema catalog. A directory move left the package compiler's input list stale. The intended repair adds the generated directory to the client project while keeping generated sources at their canonical path. The inventory records the producer chain, its inputs, and the resulting files by content digest.
