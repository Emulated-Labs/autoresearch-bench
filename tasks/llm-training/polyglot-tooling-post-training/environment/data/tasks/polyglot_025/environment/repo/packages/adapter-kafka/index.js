'use strict';
const { EventEmitter } = require('eventemitter3');
const generated = require('@stream/generated');
exports.create = generated.create;
exports.createChannel = () => new EventEmitter();
