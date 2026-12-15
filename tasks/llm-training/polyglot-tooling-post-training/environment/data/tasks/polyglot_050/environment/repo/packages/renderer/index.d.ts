import type { Document } from '@folio/model';
import type { Theme } from '@folio/theme-api';
export interface Renderer { render(doc: Document, theme?: Theme): string }
export const defaultRenderer: Renderer;
export function render(doc: Document, theme?: Theme): string;
export const defaultClass: string;
