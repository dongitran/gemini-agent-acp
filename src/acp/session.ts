/**
 * session.ts — Per-session conversational state, checkpoint snapshots, rollback/commit invariants,
 * and pending steering queue.
 */

import type { SessionMcp } from '../session-mcp.js';
import type { GeminiContent, ThinkingLevel } from '../types.js';

export interface SteerRecord {
  eventId?: string;
  text: string;
  delivered: boolean;
}

export interface SessionInit {
  id: string;
  model: string;
  thinkingLevel?: ThinkingLevel;
  systemInstruction: string | null;
}

/** Holds mutable conversation history and turn lifecycle state for one ACP session. */
export class SessionState {
  public readonly id: string;
  public model: string;
  public thinkingLevel?: ThinkingLevel;
  public thinkingLevelOverridden = false;
  public systemInstruction: string | null;
  /** Set when `session/new` asked for HTTP MCP servers; otherwise turns use the shared client. */
  public mcp?: SessionMcp;
  public contents: GeminiContent[] = [];
  public currentPromptIndex = 0;
  public pendingSteers: string[] = [];
  public activePromptId: string | number | null = null;
  public cancelRequested = false;
  public abortController: AbortController | null = null;

  private checkpointContents: GeminiContent[] = [];
  private checkpointPromptIndex = 0;
  private steerRecords: SteerRecord[] = [];

  constructor(init: SessionInit) {
    this.id = init.id;
    this.model = init.model;
    this.thinkingLevel = init.thinkingLevel;
    this.systemInstruction = init.systemInstruction;
  }

  /** Captures a deep rollback checkpoint of contents and prompt anchor index. */
  takeSnapshot(): void {
    this.checkpointContents = structuredClone(this.contents);
    this.checkpointPromptIndex = this.currentPromptIndex;
  }

  /**
   * Commits current contents as the new checkpoint; refuses after `cancelRequested` so a
   * cancelled turn never leaks partial mutations into subsequent prompts.
   */
  commit(): void {
    if (this.cancelRequested) {
      throw new Error(`Cannot commit cancelled turn on session ${this.id}`);
    }
    this.checkpointContents = structuredClone(this.contents);
    this.checkpointPromptIndex = this.currentPromptIndex;
  }

  /** Restores contents and prompt index from the last snapshot and drops queued steers. */
  rollback(): void {
    if (this.abortController) {
      this.abortController.abort('rollback');
      this.abortController = null;
    }
    this.pendingSteers = [];
    this.contents = structuredClone(this.checkpointContents);
    this.currentPromptIndex = this.checkpointPromptIndex;
  }

  /** Queues an injected steer along with optional telemetry metadata. */
  queueSteer(rawText: string, formattedText: string, eventId?: string): void {
    this.pendingSteers.push(formattedText);
    this.steerRecords.push(eventId ? { eventId, text: rawText, delivered: false } : { text: rawText, delivered: false });
  }

  /** Moves all pending steers into `contents` as user text turns and returns how many entered history. */
  flushSteers(): number {
    if (this.pendingSteers.length === 0) {
      return 0;
    }
    const count = this.pendingSteers.length;
    for (const text of this.pendingSteers) {
      this.contents.push({ role: 'user', parts: [{ text }] });
    }
    this.pendingSteers = [];
    for (const rec of this.steerRecords) {
      rec.delivered = true;
    }
    return count;
  }

  /** Drains steer telemetry records accumulated during the current turn. */
  consumeSteerRecords(): SteerRecord[] {
    const records = this.steerRecords;
    this.steerRecords = [];
    return records;
  }
}
