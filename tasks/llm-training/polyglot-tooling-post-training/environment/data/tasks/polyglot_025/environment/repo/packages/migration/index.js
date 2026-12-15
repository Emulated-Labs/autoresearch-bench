'use strict';
const generated = require('@stream/next-generated');
if (!generated.accept(generated.create())) throw new Error('next runtime identity mismatch');
console.log('migration ready');
