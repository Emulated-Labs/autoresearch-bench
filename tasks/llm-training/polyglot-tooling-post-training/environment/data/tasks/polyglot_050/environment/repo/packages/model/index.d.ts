export interface Document { title: string; blocks: Array<{type: string; text: string}> }
export function document(title: string, blocks: Document["blocks"]): Document;
export function plainText(doc: Document): string;
