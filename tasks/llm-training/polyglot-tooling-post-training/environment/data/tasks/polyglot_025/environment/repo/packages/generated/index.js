'use strict';
const { Timestamp } = require('@bufbuild/protobuf');
exports.create = () => new Timestamp({seconds: 1n});
