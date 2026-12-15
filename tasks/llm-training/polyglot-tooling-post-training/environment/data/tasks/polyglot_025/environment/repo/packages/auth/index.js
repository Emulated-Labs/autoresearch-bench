'use strict';
const { z } = require('zod');
const Credentials = z.object({ token: z.string().min(1) });
exports.headers = input => ({ authorization: `Bearer ${Credentials.parse(input).token}` });
