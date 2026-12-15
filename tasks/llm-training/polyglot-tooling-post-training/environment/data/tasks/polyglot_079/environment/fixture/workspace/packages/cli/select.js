// Existing selector; libc handling needs review.
exports.helper = (os, cpu, libc) => `@ledger-lens/helper-${os}-${cpu}${os === 'linux' ? '-gnu' : ''}`;
