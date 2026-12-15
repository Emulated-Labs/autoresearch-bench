async function compile(source, options) {
  return (await import('../../core/src/index.js')).compile(source, options);
}
module.exports = { compile };
