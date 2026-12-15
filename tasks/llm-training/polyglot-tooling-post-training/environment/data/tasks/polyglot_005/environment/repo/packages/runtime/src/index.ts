import { createClient } from '@service/client';
export const connect = (url: string) => createClient(url);
