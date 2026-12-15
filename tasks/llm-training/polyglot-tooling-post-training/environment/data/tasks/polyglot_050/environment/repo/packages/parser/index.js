import { document } from '@folio/model';
export function parse(source) { const lines=source.trim().split(/\r?\n/); return document(lines.shift().replace(/^# /,''), lines.map(text=>({type:'paragraph',text}))); }
