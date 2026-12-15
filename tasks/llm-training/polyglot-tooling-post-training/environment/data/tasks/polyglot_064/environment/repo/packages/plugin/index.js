const policy = require('@review/policy');
exports.run = (before, after, plugins = []) => plugins.reduce((items, plugin) => plugin(items), policy.review(before, after));
