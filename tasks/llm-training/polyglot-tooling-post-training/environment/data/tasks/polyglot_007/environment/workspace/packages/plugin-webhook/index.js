'use strict';
exports.name = "plugin-webhook";
exports.version = "1.1.5";
exports.register = sdk => { if (!sdk || sdk.apiMajor !== 2) throw Error('SDK mismatch'); return { plugin: exports.name, sdk }; };
