export function document(title, blocks) { return {title, blocks}; }
export function plainText(doc) { return doc.blocks.map(x => x.text).join('\n'); }
