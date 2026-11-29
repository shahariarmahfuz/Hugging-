import type { ConnectionSettings, Conversation } from "@/types/chat";

const CONV_STORAGE_KEY = "lina_ai_sessions_v1";
const ACTIVE_CONV_KEY = "lina_ai_active_v1";
const MAX_STORED_CONVERSATIONS = 50;

export const DEFAULT_SETTINGS: ConnectionSettings = {
  mcpConfigJson: "",
  targetUrl: "",
  mcpApiKey: "",
  thinkingMode: false,
  agentMode: true,
  permissionMode: "normal",
  theme: "dark",
  maxNewTokens: 768,
};

export function loadSettings(): ConnectionSettings {
  if (typeof window === "undefined") return { ...DEFAULT_SETTINGS };
  const maxTokRaw = Number(localStorage.getItem("nextegg_max_tokens") || "768");
  const savedTheme = localStorage.getItem("lina_ai_theme");
  const agentStored = localStorage.getItem("lina_agent_mode");
  const permStored = localStorage.getItem("lina_permission_mode");
  return {
    mcpConfigJson: localStorage.getItem("nextegg_mcp_json") || "",
    targetUrl: localStorage.getItem("nextegg_target_url") || "",
    mcpApiKey: localStorage.getItem("nextegg_mcp_key") || "",
    thinkingMode: localStorage.getItem("nextegg_thinking_mode") === "1",
    agentMode: agentStored === null ? true : agentStored === "1",
    permissionMode: permStored === "turbo" ? "turbo" : "normal",
    theme: savedTheme === "light" ? "light" : "dark",
    maxNewTokens: Number.isFinite(maxTokRaw) ? Math.min(2048, Math.max(256, maxTokRaw)) : 768,
  };
}

export function saveSettings(settings: ConnectionSettings): void {
  if (typeof window === "undefined") return;
  localStorage.setItem("nextegg_mcp_json", settings.mcpConfigJson.trim());
  localStorage.setItem("nextegg_target_url", settings.targetUrl.trim());
  localStorage.setItem("nextegg_mcp_key", settings.mcpApiKey.trim());
  localStorage.setItem("nextegg_thinking_mode", settings.thinkingMode ? "1" : "0");
  localStorage.setItem("lina_agent_mode", settings.agentMode ? "1" : "0");
  localStorage.setItem("lina_permission_mode", settings.permissionMode === "turbo" ? "turbo" : "normal");
  localStorage.setItem("lina_ai_theme", settings.theme);
  localStorage.setItem("nextegg_max_tokens", String(settings.maxNewTokens));
}

const PLACEHOLDER_KEY_RE =
  /^(?:<[^>]+>|your[_\-\s]*mcp[_\-\s]*key|your[_\-\s]*api[_\-\s]*key|egg_mcp_\.\.\.|\.\.\.|changeme|replace[_\-\s]*me)$/i;

export function isPlaceholderMcpKey(val?: string | null): boolean {
  const clean = (val || "").trim();
  if (!clean) return false;
  return PLACEHOLDER_KEY_RE.test(clean) || (clean.startsWith("<") && clean.endsWith(">"));
}

export function normalizeAppBaseUrl(raw?: string | null): string {
  const s = (raw || "").trim().replace(/\/+$/, "");
  if (!s) return "";
  try {
    const u = new URL(s);
    const cleanPath = u.pathname.replace(/\/+$/, "").replace(/\/api\/v1(\/mcp)?$/i, "").replace(/\/mcp$/i, "");
    return `${u.protocol}//${u.host}${cleanPath}`.toLowerCase();
  } catch {
    return s.replace(/\/api\/v1(\/mcp)?$/i, "").toLowerCase();
  }
}

function stripCodeFence(raw: string): string {
  const s = raw.trim();
  if (!s.startsWith("```")) return s;
  const lines = s.split(/\r?\n/);
  if (lines.length && lines[0].trim().startsWith("```")) lines.shift();
  if (lines.length && lines[lines.length - 1].trim().startsWith("```")) lines.pop();
  return lines.join("\n").trim();
}

function parseCompactSlmSnippet(raw: string): {
  targetUrl?: string;
  mcpApiKey?: string;
  placeholderKeyDetected?: boolean;
} {
  const urlMatch = raw.match(/(?:MCP_URL|SERVER_URL|URL)\s*[:=]\s*["'](https?:\/\/[^"'\s]+)["']/i);
  const authMatch = raw.match(/["']?Authorization["']?\s*[:=]\s*["']\s*Bearer\s+([^"'\s}]+)["']/i);
  const xKeyMatch = raw.match(/["']?x-api-key["']?\s*[:=]\s*["']([^"'\s}]+)["']/i);
  const targetUrl = urlMatch?.[1]?.trim();
  const rawKey = authMatch?.[1]?.trim() || xKeyMatch?.[1]?.trim();
  const placeholderKeyDetected = Boolean(rawKey && isPlaceholderMcpKey(rawKey));
  return {
    targetUrl: targetUrl || undefined,
    mcpApiKey: rawKey && !placeholderKeyDetected ? rawKey : undefined,
    placeholderKeyDetected,
  };
}

export function parseMcpConfigJson(raw: string): {
  targetUrl?: string;
  mcpApiKey?: string;
  placeholderKeyDetected?: boolean;
  parsedOk?: boolean;
} {
  const cleaned = stripCodeFence(raw);
  if (!cleaned) return {};
  try {
    const parsed = JSON.parse(cleaned) as Record<string, unknown>;
    const srvMap = parsed.mcpServers as Record<string, Record<string, unknown>> | undefined;
    const entry = srvMap
      ? srvMap.next_egg || Object.values(srvMap)[0]
      : (parsed as Record<string, unknown>);
    const out: {
      targetUrl?: string;
      mcpApiKey?: string;
      placeholderKeyDetected?: boolean;
      parsedOk?: boolean;
    } = {};
    if (entry && typeof (entry.serverUrl || entry.url) === "string") {
      out.targetUrl = String(entry.serverUrl || entry.url).trim() || undefined;
    }
    const headers = entry?.headers as Record<string, unknown> | undefined;
    if (headers && typeof headers === "object") {
      for (const [k, v] of Object.entries(headers)) {
        if (k.toLowerCase() === "authorization" && typeof v === "string") {
          const token = v.replace(/^Bearer\s+/i, "").trim();
          if (isPlaceholderMcpKey(token)) out.placeholderKeyDetected = true;
          else if (token) out.mcpApiKey = token;
        } else if (k.toLowerCase() === "x-api-key" && typeof v === "string") {
          const token = v.trim();
          if (isPlaceholderMcpKey(token)) out.placeholderKeyDetected = true;
          else if (token) out.mcpApiKey = token;
        }
      }
    }
    out.parsedOk = Boolean(out.targetUrl || out.mcpApiKey || out.placeholderKeyDetected);
    return out;
  } catch {
    const slm = parseCompactSlmSnippet(cleaned);
    return {
      ...slm,
      parsedOk: Boolean(slm.targetUrl || slm.mcpApiKey || slm.placeholderKeyDetected),
    };
  }
}

export function loadConversations(): Conversation[] {
  if (typeof window === "undefined") return [];
  try {
    const raw =
      localStorage.getItem(CONV_STORAGE_KEY) ||
      localStorage.getItem("nextegg_ai_conversations_v1");
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as Conversation[]) : [];
  } catch {
    return [];
  }
}

export function loadActiveConversationId(): string | null {
  if (typeof window === "undefined") return null;
  try {
    return localStorage.getItem(ACTIVE_CONV_KEY);
  } catch {
    return null;
  }
}

export function saveActiveConversationId(id: string | null): void {
  if (typeof window === "undefined") return;
  try {
    if (id) localStorage.setItem(ACTIVE_CONV_KEY, id);
    else localStorage.removeItem(ACTIVE_CONV_KEY);
  } catch {
    // Ignore storage restrictions
  }
}

export function saveConversations(conversations: Conversation[]): void {
  if (typeof window === "undefined") return;
  try {
    const trimmed = conversations.slice(0, MAX_STORED_CONVERSATIONS).map((c) => ({
      ...c,
      messages: c.messages.map((m) => ({
        ...m,
        isThinkingLive: undefined,
        isAgentLive: undefined,
        isWaitingFirstToken: undefined,
        isAnswerStreaming: undefined,
        pendingApproval:
          m.pendingApproval && (m.pendingApproval.status === "approved" || m.pendingApproval.status === "rejected")
            ? m.pendingApproval
            : undefined,
      })),
    }));
    localStorage.setItem(CONV_STORAGE_KEY, JSON.stringify(trimmed));
  } catch {
    // Ignore storage quota errors
  }
}

export function createId(prefix = "id"): string {
  return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`;
}
