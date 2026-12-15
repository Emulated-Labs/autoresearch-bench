# Graph records

Use the npm lockfile's `packages` entries. Resolve a dependency by looking for `node_modules/<name>` at the requesting package's location and then at each enclosing `node_modules` level up to the workspace root. Workspace links resolve to their target entry. Traverse `dependencies` and `optionalDependencies`; do not traverse `devDependencies` or `peerDependencies`. The case roots include the required peers explicitly. Include each distinct resolved package once.

For registry packages, `source` is the lockfile's `resolved` URL and `integrity` is its `integrity` string. For workspace packages, `source` is `workspace:` followed by the workspace path, and `integrity` is `sha256-` followed by the lowercase hexadecimal SHA-256 of its repaired package.json serialized as UTF-8 JSON with keys recursively sorted, no whitespace, and non-ASCII characters unescaped. Sort packages by name, version, source, then integrity, using Unicode code point order.
