'use strict';
const yaml = require('yaml');
const generated = require('@stream/generated');
exports.create = generated.create;
exports.describe = event => yaml.stringify(event);
