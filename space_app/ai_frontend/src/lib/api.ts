import type {
  ChatApiPayload,
  ConnectionSettings,
  HealthResponse,
  StreamEvent,
  TestConnectionResponse,
} from "@/types/chat";

export function getApiBase(): string {
  if (typeof process !== "undefined" && process.env.NEXT_PUBLIC_API_BASE) {
    return process.env.NEXT_PUBLIC_API_BASE.replace(/\/+$/, "");
  }
  if (typeof window !== "undefined") {
    return window.location.pathname.startsWith("/ai") ? "/ai" : "";
  }
  return "/ai";
}

export function buildConnectionPayload(settings: ConnectionSettings): Record<string, string> {
  const payload: Record<string, string> = {};
  if (settings.mcpConfigJson.trim()) payload.mcp_config_json = settings.mcpConfigJson.trim();
  if (settings.targetUrl.trim()) payload.target_url = settings.targetUrl.trim();
  if (settings.mcpApiKey.trim()) payload.mcp_api_key = settings.mcpApiKey.trim();
  return payload;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${getApiBase()}/health`, { cache: "no-store" });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return (await res.json()) as HealthResponse;
}

export async function testMcpConnection(
  settings: ConnectionSettings,
): Promise<TestConnectionResponse> {
  const res = await fetch(`${getApiBase()}/api/test-connection`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(buildConnectionPayload(settings)),
  });
  return (await res.json()) as TestConnectionResponse;
}

export async function commitDailyBatch(
  commitArgs: Record<string, unknown>,
  settings: ConnectionSettings,
): Promise<{
  ok: boolean;
  summary_bn?: string;
  arguments?: Record<string, unknown>;
  mcp_result?: unknown;
  detail?: string;
}> {
  const res = await fetch(`${getApiBase()}/api/commit`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      arguments: commitArgs,
      ...buildConnectionPayload(settings),
    }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    return {
      ok: false,
      summary_bn: data.summary_bn || `সেভ ব্যর্থ হয়েছে: ${data.detail || res.statusText}`,
      mcp_result: data.mcp_result || null,
    };
  }
  return data;
}

export async function streamChat(params: {
  messages: Array<{ role: "user" | "assistant"; content: string }>;
  settings: ConnectionSettings;
  maxNewTokens: number;
  signal: AbortSignal;
  onEvent: (ev: StreamEvent) => void;
}): Promise<ChatApiPayload | null> {
  const res = await fetch(`${getApiBase()}/api/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal: params.signal,
    body: JSON.stringify({
      messages: params.messages,
      mode: params.settings.agentMode ? "hisab" : "chat",
      thinking: Boolean(params.settings.thinkingMode),
      auto_approve: params.settings.permissionMode === "turbo",
      max_new_tokens: params.maxNewTokens,
      ...buildConnectionPayload(params.settings),
    }),
  });

  if (!res.ok) {
    const errText = await res.text().catch(() => "");
    throw new Error(errText || `HTTP ${res.status}`);
  }

  let finalPayload: ChatApiPayload | null = null;
  const handleLine = (raw: string) => {
    const line = raw.trim();
    if (!line) return;
    const ev = JSON.parse(line) as StreamEvent;
    if (ev.type === "done") {
      finalPayload = ev.payload;
    }
    params.onEvent(ev);
  };

  if (res.body && res.body.getReader) {
    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let nl = buffer.indexOf("\n");
      while (nl >= 0) {
        handleLine(buffer.slice(0, nl));
        buffer = buffer.slice(nl + 1);
        nl = buffer.indexOf("\n");
      }
    }
    buffer += decoder.decode();
    if (buffer.trim()) handleLine(buffer);
  } else {
    const full = await res.text();
    for (const line of full.split("\n")) {
      handleLine(line);
    }
  }

  return finalPayload;
}

export async function submitApprovalDecision(
  approvalId: string,
  decision: "approve" | "approve_turn" | "approve_turbo" | "reject",
): Promise<{ ok: boolean }> {
  const res = await fetch(`${getApiBase()}/api/chat/approve`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      approval_id: approvalId,
      decision,
    }),
  });
  if (!res.ok) {
    const errText = await res.text().catch(() => "");
    throw new Error(errText || `HTTP ${res.status}`);
  }
  return (await res.json()) as { ok: boolean };
}
