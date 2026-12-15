import { createServer } from 'node:http';
createServer((req,res)=>{res.end('Folio preview development server');}).listen(3000,()=>console.log('preview listening on 3000'));
