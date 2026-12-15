const fs = require('fs');
const {Command} = require('commander');
const {read} = require('@review/parser');
const {run} = require('@review/plugin');
const program = new Command();
program.argument('<before>').argument('<after>').action(async (before, after) => console.log(JSON.stringify(run(await read(fs.readFileSync(before, 'utf8')), await read(fs.readFileSync(after, 'utf8'))))));
program.parseAsync();
