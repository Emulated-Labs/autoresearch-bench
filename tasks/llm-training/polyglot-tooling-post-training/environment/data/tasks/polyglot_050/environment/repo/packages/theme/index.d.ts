import type { Renderer } from '@folio/renderer';
import type { Document } from '@folio/model';
import type { Theme } from '@folio/theme-api';
export const defaultTheme: Theme & { renderer: Renderer };
export function normalizeTheme(theme?: Theme): Theme;
export function applyTheme(doc: Document, theme: Theme): Theme & {title: string; text: string};
