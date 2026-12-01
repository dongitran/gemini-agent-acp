/**
 * nostr.ts — Pure Nostr context envelope parsing and posted event ID extraction.
 */

export interface NostrMetadata {
  threadRootId?: string;
  eventId?: string;
  channelId?: string;
  channelName?: string;
  replyToId?: string;
  senderName?: string;
  senderPubkey?: string;
}

/**
 * Matches a posted Buzz/Nostr 64-hex event ID in JSON, escaped JSON, reply tool text, or shell env strings.
 */
export const POSTED_OUTPUT_PATTERN = /\bevent_id\\?["']?\s*[:=]?\s*\\?["']?([0-9a-f]{64})(?![0-9a-f])/i;

/**
 * Parses the Nostr context envelope injected by buzz-acp into prompt text,
 * isolating the latest `Event ID:` block when steers or earlier context appear.
 */
export function parseNostrContext(rawText: unknown): NostrMetadata {
  const result: NostrMetadata = {};
  if (typeof rawText !== 'string' || !rawText) {
    return result;
  }

  const lastEventIdx = rawText.lastIndexOf('Event ID:');
  const contextSnippet = lastEventIdx !== -1 ? rawText.slice(Math.max(0, lastEventIdx - 200)) : rawText;

  const rootMatch =
    contextSnippet.match(/Thread root:\s*([a-f0-9]{64})/i) ?? contextSnippet.match(/\broot=([a-f0-9]{64})\b/i);
  if (rootMatch?.[1]) {
    result.threadRootId = rootMatch[1].toLowerCase();
  }

  const eventMatch = contextSnippet.match(/Event ID:\s*([a-f0-9]{64})/i);
  if (eventMatch?.[1]) {
    result.eventId = eventMatch[1].toLowerCase();
    if (!result.threadRootId) {
      result.threadRootId = result.eventId;
    }
  }

  const channelMatch = contextSnippet.match(/#([a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12})/i);
  if (channelMatch?.[1]) {
    result.channelId = channelMatch[1].toLowerCase();
  }

  const channelNameMatch = contextSnippet.match(/Channel:\s*([a-zA-Z0-9_-]+)\s*\(/i);
  if (channelNameMatch?.[1]) {
    result.channelName = channelNameMatch[1];
  }

  const parentMatch = contextSnippet.match(/\bparent=([a-f0-9]{64})\b/i);
  if (parentMatch?.[1]) {
    result.replyToId = parentMatch[1].toLowerCase();
  }

  const fromMatch = contextSnippet.match(/From:\s*([^(]+?)\s*\(.*?hex:\s*([a-f0-9]{64})\)/i);
  if (fromMatch?.[1] && fromMatch[2]) {
    result.senderName = fromMatch[1].trim();
    result.senderPubkey = fromMatch[2].toLowerCase();
  }

  return result;
}

/** Extracts the lowercase 64-hex posted Nostr event ID from a reply tool or shell output. */
export function extractPostedEventId(output: unknown): string | undefined {
  let text = '';
  if (typeof output === 'string') {
    text = output;
    try {
      const parsed = JSON.parse(output) as Record<string, unknown>;
      if (typeof parsed.stdout === 'string') {
        text += ` ${parsed.stdout}`;
      }
    } catch {
      // Non-JSON tool output
    }
  } else if (output !== null && typeof output === 'object') {
    const rec = output as Record<string, unknown>;
    text = JSON.stringify(output);
    if (typeof rec.stdout === 'string') {
      text += ` ${rec.stdout}`;
    }
  }
  if (!text) {
    return undefined;
  }
  const match = POSTED_OUTPUT_PATTERN.exec(text.slice(0, 8192));
  return match?.[1] ? match[1].toLowerCase() : undefined;
}
