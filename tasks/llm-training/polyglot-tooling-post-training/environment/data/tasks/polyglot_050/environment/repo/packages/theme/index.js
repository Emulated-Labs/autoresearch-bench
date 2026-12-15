import { defaultRenderer } from '@folio/renderer';
import { themeContext } from '@folio/theme-api';
const fallback = 'paper';
export const defaultTheme = { className: 'paper', renderer: { render(...args) { return defaultRenderer.render(...args); } } };
export function normalizeTheme(theme) { return {className: theme?.className || fallback}; }
export function applyTheme(doc, theme) { return { ...themeContext(doc), ...normalizeTheme(theme) }; }
