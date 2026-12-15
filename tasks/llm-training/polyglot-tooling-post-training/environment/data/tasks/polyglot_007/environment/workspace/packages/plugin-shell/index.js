'use strict';
exports.name = "plugin-shell";
exports.version = "1.1.4";
exports.register = sdk => { if (!sdk || sdk.apiMajor !== 2) throw Error('SDK mismatch'); return { plugin: exports.name, sdk }; };
