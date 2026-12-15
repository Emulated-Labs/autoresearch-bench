import { plainText } from '@folio/model';
import { normalizeTheme } from '@folio/theme';
export const defaultClass = normalizeTheme().className;
export const defaultRenderer = { render(doc, theme) { const t=normalizeTheme(theme); return `<article class="${t.className}"><h1>${doc.title}</h1><p>${plainText(doc)}</p></article>`; } };
export function render(doc, theme) { return defaultRenderer.render(doc, theme); }
