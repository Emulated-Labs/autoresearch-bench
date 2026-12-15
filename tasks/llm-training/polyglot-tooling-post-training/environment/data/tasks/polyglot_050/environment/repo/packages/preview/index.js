import { parse } from '@folio/parser';
import { render } from '@folio/renderer';
import { defaultTheme } from '@folio/theme';
export function preview(source, theme=defaultTheme) { return render(parse(source),theme); }
