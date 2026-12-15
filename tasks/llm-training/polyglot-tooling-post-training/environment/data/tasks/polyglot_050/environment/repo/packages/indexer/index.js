import { parse } from '@folio/parser';
import { plainText } from '@folio/model';
export function index(source) { const doc=parse(source); return {title:doc.title, terms:plainText(doc).toLowerCase().split(/\W+/).filter(Boolean)}; }
