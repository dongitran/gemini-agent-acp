/** Wire types for the Gemini Developer API (`v1beta`), ACP JSON-RPC frames, and shared error classes. */

export type ThinkingLevel = 'MINIMAL' | 'LOW' | 'MEDIUM' | 'HIGH' | 'XHIGH';

export interface GeminiFunctionCall {
  id?: string;
  name: string;
  args?: Record<string, unknown>;
}

export interface GeminiFunctionResponse {
  id?: string;
  name: string;
  response: Record<string, unknown>;
}

export interface GeminiPart {
  text?: string;
  thought?: boolean;
  thoughtSignature?: string;
  functionCall?: GeminiFunctionCall;
  functionResponse?: GeminiFunctionResponse;
  [key: string]: unknown;
}

export interface GeminiContent {
  role: 'user' | 'model';
  parts: GeminiPart[];
}

export interface GeminiFunctionDeclaration {
  name: string;
  description: string;
  parametersJsonSchema: Record<string, unknown>;
}

export interface GeminiThinkingConfig {
  thinkingLevel?: ThinkingLevel;
  thinkingBudget?: number;
  includeThoughts?: boolean;
}

export interface SafetySetting {
  category: string;
  threshold: string;
}

export interface GeminiGenerateRequest {
  contents: GeminiContent[];
  systemInstruction?: { parts: { text: string }[] };
  tools?: { functionDeclarations: GeminiFunctionDeclaration[] }[];
  generationConfig?: {
    temperature?: number;
    thinkingConfig?: GeminiThinkingConfig;
  };
  safetySettings?: SafetySetting[];
  store?: boolean;
}

export interface GeminiUsageMetadata {
  promptTokenCount?: number;
  cachedContentTokenCount?: number;
  candidatesTokenCount?: number;
  thoughtsTokenCount?: number;
  toolUsePromptTokenCount?: number;
  totalTokenCount?: number;
  serviceTier?: string;
}

export interface GeminiCandidate {
  content?: GeminiContent;
  finishReason?: string;
  continuationToken?: string;
}

export interface GeminiSSEChunk {
  candidates?: GeminiCandidate[];
  promptFeedback?: { blockReason?: string };
  usageMetadata?: GeminiUsageMetadata;
  modelVersion?: string;
  responseId?: string;
}

export type ErrorClass =
  | 'auth'
  | 'quota'
  | 'unavailable'
  | 'server'
  | 'stall'
  | 'timeout'
  | 'network'
  | 'refusal'
  | 'malformed_output'
  | 'account'
  | 'history_invalid'
  | 'model_config'
  | 'bad_request'
  | 'cancelled'
  | 'other';

export type CountTokensResult =
  | { ok: true }
  | {
      ok: false;
      kind: 'invalid_schema' | 'auth' | 'transient';
      status?: number;
      message: string;
    };

export interface JSONRPCRequest {
  jsonrpc?: string;
  id?: string | number | null;
  method?: string;
  params?: Record<string, unknown>;
}

export interface JSONRPCErrorObject {
  code: number;
  message: string;
  data?: unknown;
}

export interface JSONRPCResponse {
  jsonrpc: '2.0';
  id: string | number;
  result?: unknown;
  error?: JSONRPCErrorObject;
}

export interface JSONRPCNotification {
  jsonrpc: '2.0';
  method: string;
  params?: Record<string, unknown>;
}
