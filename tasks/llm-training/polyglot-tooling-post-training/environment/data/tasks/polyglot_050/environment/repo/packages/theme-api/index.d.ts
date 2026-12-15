import type { Document } from '@folio/model';
export interface Theme { className: string }
export function themeContext(doc: Document): {title: string; text: string};
