'use strict';
const { Timestamp } = require('@bufbuild/protobuf');
exports.accept = value => value instanceof Timestamp;
