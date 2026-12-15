export const defaults = values => ({ name: 'defaults', apply(config) { return { ...values, ...config }; } });
