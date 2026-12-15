export interface ProducerConfig { version: string; offers: string[]; capabilities: string[] }
export interface CursorPage { cursor: string; limit: number }
export interface Namespace { tenant: string; name: string }
