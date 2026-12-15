export interface RequestContext { serviceId: string }
export const context = (serviceId: string): RequestContext => ({serviceId});
