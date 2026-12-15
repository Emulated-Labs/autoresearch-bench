const parser = require('@apidevtools/swagger-parser');
const YAML = require('yaml');
exports.read = text => parser.validate(YAML.parse(text));
