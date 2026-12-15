'use strict';
const { z } = require('zod');
const Event = z.object({ stream: z.string().min(1), sequence: z.number().int().nonnegative(), payload: z.string() });
exports.Event = Event;
exports.parse = input => Event.parse(input);
