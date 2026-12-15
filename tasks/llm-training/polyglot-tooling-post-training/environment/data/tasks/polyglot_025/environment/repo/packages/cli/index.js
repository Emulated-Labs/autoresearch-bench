'use strict';
const { Command } = require('commander');
const { parse } = require('@stream/schema');
const program = new Command();
program.command('validate').argument('<event>').action(event => console.log(JSON.stringify(parse(JSON.parse(event)))));
program.parse();
