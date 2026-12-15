// A compact generated-style parser for line-oriented configuration documents.
export function parse(source) {
  const result = [];
  for (const [index, line] of source.split(/\r?\n/).entries()) {
    const text = line.trim();
    if (!text || text.startsWith('#')) continue;
    const match = /^([A-Za-z_][\w.-]*)\s*=\s*(.*?)\s*$/.exec(text);
    if (!match) throw new SyntaxError(`line ${index + 1}: expected key=value`);
    result.push({ key: match[1], value: match[2], line: index + 1 });
  }
  return result;
}
