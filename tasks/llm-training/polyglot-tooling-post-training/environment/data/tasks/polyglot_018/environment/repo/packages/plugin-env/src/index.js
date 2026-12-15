export const environment = (env, prefix = 'CFG_') => ({
  name: 'environment',
  apply(config) {
    const additions = {};
    for (const key of Object.keys(env).sort()) if (key.startsWith(prefix)) additions[key.slice(prefix.length).toLowerCase()] = env[key];
    return { ...config, ...additions };
  }
});
