module.exports = {
  testMatch: ['<rootDir>/packages/**/*.test.js'],
  testEnvironment: 'node',
  clearMocks: true,
  snapshotFormat: { escapeString: false, printBasicPrototype: false }
};
