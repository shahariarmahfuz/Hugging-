export type AgentToolKind = "plan" | "search" | "code" | "verify";

export interface AgentTimelineStep {
  id: string;
  status: "running" | "done";
  statusBanner?: string;
  label: string;
  tool: AgentToolKind;
  preview?: string;
  durationText?: string;
  startedAt?: number;
}

export interface ExecutedToolStep {
  tool: string;
  arguments?: Record<string, unknown>;
  mcp_result?: {
    ok?: boolean;
    is_error?: boolean;
    data?: unknown;
    error?: string;
  } | null;
  summary_bn?: string;
}

export type PermissionMode = "normal" | "turbo";

export interface PendingApprovalRequest {
  approvalId: string;
  stepId?: string;
  tool: string;
  title: string;
  summary: string;
  details: string[];
  arguments: Record<string, unknown>;
  status: "pending" | "approving" | "approved" | "rejected";
  decision?: string;
}

export interface ChatTurnMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  /** Compact history payload sent back to backend on subsequent turns */
  historyContent?: string;
  createdAt: string;
  /** Live or persisted thinking trace (clean prose, never JSON) */
  thinking?: string;
  thoughtSeconds?: string;
  thinkingCollapsed?: boolean;
  /** Live or persisted vertical timeline agent steps (human-readable, never JSON) */
  agentSteps?: AgentTimelineStep[];
  agentStatusBanner?: string;
  agentSeconds?: string;
  agentCollapsed?: boolean;
  /** Live phase indicators while streaming */
  isThinkingLive?: boolean;
  isAgentLive?: boolean;
  isWaitingFirstToken?: boolean;
  isAnswerStreaming?: boolean;
  /** Interactive Normal Mode permission card */
  pendingApproval?: PendingApprovalRequest | null;
  /** Optional 1-tap commit_daily_batch arguments */
  pendingCommitArgs?: Record<string, unknown> | null;
  commitDone?: boolean;
}

export interface Conversation {
  id: string;
  title: string;
  createdAt: string;
  updatedAt: string;
  messages: ChatTurnMessage[];
}

export interface ConnectionSettings {
  mcpConfigJson: string;
  targetUrl: string;
  mcpApiKey: string;
  thinkingMode: boolean;
  agentMode: boolean;
  permissionMode: PermissionMode;
  theme: "dark" | "light";
  maxNewTokens: number;
}

export interface HealthResponse {
  status: string;
  model: string;
  device: string;
  lora: boolean;
  lora_version: string | null;
  default_target_app_url: string;
  mcp_connected: boolean;
  frontend_ready?: boolean;
}

export interface TestConnectionResponse {
  ok: boolean;
  mcp_url?: string;
  app_url?: string;
  server_info?: { name?: string; version?: string } | null;
  tools_count?: number;
  error?: string | null;
}

export interface ChatApiPayload {
  reply?: string;
  history_content?: string;
  summary_bn?: string;
  elapsed_sec?: number;
  tokens?: number;
  pending_commit_args?: Record<string, unknown> | null;
  tools_executed?: ExecutedToolStep[];
  tool?: string;
  arguments?: unknown;
  mcp_result?: unknown;
}

export type StreamEvent =
  | { type: "step_start"; step?: number; label?: string }
  | { type: "token"; step?: number; delta?: string }
  | { type: "thought"; delta?: string }
  | { type: "thought_done" }
  | {
      type: "agent_step";
      id: string;
      status: "running" | "done";
      statusBanner?: string;
      label: string;
      tool: AgentToolKind;
      preview?: string;
    }
  | { type: "answer_delta"; delta?: string }
  | { type: "plan"; tasks?: string[] }
  | {
      type: "approval_required";
      approval_id: string;
      step_id?: string;
      tool: string;
      title: string;
      summary: string;
      details?: string[];
      arguments?: Record<string, unknown>;
    }
  | {
      type: "approval_resolved";
      approval_id: string;
      step_id?: string;
      tool: string;
      decision: string;
      approved: boolean;
    }
  | { type: "ping" }
  | { type: "step_done"; step?: number; summary_bn?: string }
  | { type: "done"; payload: ChatApiPayload }
  | { type: "error"; detail?: string };
