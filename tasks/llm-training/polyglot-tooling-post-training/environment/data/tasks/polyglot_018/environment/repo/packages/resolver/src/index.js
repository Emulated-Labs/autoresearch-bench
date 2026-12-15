export function resolve(records, lookup = {}) {
  const out = {};
  for (const { key, value } of records) {
    out[key] = value.replace(/\$\{([A-Za-z_][\w.-]*)\}/g, (_, name) => {
      if (!Object.hasOwn(lookup, name)) throw new Error(`missing variable: ${name}`);
      return String(lookup[name]);
    });
  }
  return out;
}
