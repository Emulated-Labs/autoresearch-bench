const sdk=require('../packages/sdk');
for (const p of ['http','cron','mail','sql','shell','webhook']) require('../packages/plugin-'+p).register(sdk);
console.log('registration ok');
