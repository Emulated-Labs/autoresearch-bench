export type { Common } from './common';
export type { Service } from './service';
export type { Incident } from './incident';
export interface ServiceClient { endpoint: string }
export function createClient(endpoint: string): ServiceClient { return { endpoint }; }
