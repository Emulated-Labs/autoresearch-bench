import { render } from '@folio/renderer';
import { defaultTheme } from '@folio/theme';
import { parse } from '@folio/parser';
console.log(render(parse('# Hello\nWorld'), defaultTheme));
