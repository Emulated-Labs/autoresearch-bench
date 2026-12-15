import { defaultTheme } from '@folio/theme';
import { render } from '@folio/renderer';
import { parse } from '@folio/parser';
console.log(render(parse('# Hello\nWorld'), defaultTheme));
