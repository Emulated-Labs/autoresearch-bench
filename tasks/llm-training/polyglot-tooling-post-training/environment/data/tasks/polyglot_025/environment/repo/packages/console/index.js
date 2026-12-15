'use strict';
const generated = require('@stream/generated');
const http = require('@stream/adapter-http');
if (!http.accept(generated.create())) throw new Error('protocol runtime identity mismatch');
console.log('console ready');
