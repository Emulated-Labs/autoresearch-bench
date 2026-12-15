'use strict';
exports.name = "plugin-sql";
exports.version = "1.1.3";
exports.register = sdk => { if (!sdk || sdk.apiMajor !== 2) throw Error('SDK mismatch'); return { plugin: exports.name, sdk }; };
