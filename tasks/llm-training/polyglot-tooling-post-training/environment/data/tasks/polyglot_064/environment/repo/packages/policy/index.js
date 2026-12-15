const {difference} = require('lodash');
exports.review = (before, after) => difference(Object.keys(before.paths), Object.keys(after.paths)).map(path => ({path, severity: 'breaking'}));
