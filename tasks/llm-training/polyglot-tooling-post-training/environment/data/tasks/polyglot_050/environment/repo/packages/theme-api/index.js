import { plainText } from '@folio/model';
export function themeContext(doc) { return {title:doc.title, text:plainText(doc)}; }
