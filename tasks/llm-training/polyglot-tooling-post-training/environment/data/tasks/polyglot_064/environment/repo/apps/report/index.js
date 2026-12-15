const {marked} = require('marked');
const {run} = require('@review/plugin');
exports.render = (before, after) => marked.parse('# Compatibility report\n\n' + run(before, after).map(x => `- ${x.severity}: ${x.path}`).join('\n'));
