"use client";

import { useState } from "react";
import type { AgentToolKind, ChatTurnMessage } from "@/types/chat";
import { copyTextSafe, renderMarkdown } from "@/lib/markdown";

interface MessageListProps {
  messages: ChatTurnMessage[];
  isStreaming: boolean;
  onToggleSection: (msgId: string, kind: "thinking" | "agent") => void;
  onCommitBatch: (msgId: string, args: Record<string, unknown>) => void;
  onApproveAction: (
    msgId: string,
    approvalId: string,
    decision: "approve" | "approve_turn" | "approve_turbo" | "reject",
  ) => void;
  committingId: string | null;
}

function ToolIcon({ kind }: { kind: AgentToolKind }) {
  if (kind === "search") {
    return (
      <svg
        width="13"
        height="13"
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
        aria-hidden="true"
      >
        <circle cx="11" cy="11" r="7.2" />
        <path d="m20 20-3.8-3.8" />
      </svg>
    );
  }
  if (kind === "code") {
    return (
      <svg
        width="13"
        height="13"
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
        aria-hidden="true"
      >
        <polyline points="16 18 22 12 16 6" />
        <polyline points="8 6 2 12 8 18" />
      </svg>
    );
  }
  if (kind === "verify") {
    return (
      <svg
        width="13"
        height="13"
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
        aria-hidden="true"
      >
        <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" />
        <path d="m9 12 2 2 4-4" />
      </svg>
    );
  }
  return (
    <svg
      width="13"
      height="13"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <line x1="9" y1="6" x2="20" y2="6" />
      <line x1="9" y1="12" x2="20" y2="12" />
      <line x1="9" y1="18" x2="20" y2="18" />
      <circle cx="4.5" cy="6" r="1.2" fill="currentColor" stroke="none" />
      <circle cx="4.5" cy="12" r="1.2" fill="currentColor" stroke="none" />
      <circle cx="4.5" cy="18" r="1.2" fill="currentColor" stroke="none" />
    </svg>
  );
}

function ChevronSvg() {
  return (
    <svg
      className="trace-chevron"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d="m6 9 6 6 6-6" />
    </svg>
  );
}

function ClipboardSvg() {
  return (
    <svg
      width="16"
      height="16"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.75"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <rect width="14" height="14" x="8" y="8" rx="2" ry="2" />
      <path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2" />
    </svg>
  );
}

function CheckSvg() {
  return (
    <svg
      width="16"
      height="16"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2.1"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d="M20 6 9 17l-5-5" />
    </svg>
  );
}

const CHECK_SVG_STRING = `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20 6 9 17l-5-5"></path></svg>`;
const CLIPBOARD_SVG_STRING = `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect width="14" height="14" x="8" y="8" rx="2" ry="2"></rect><path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2"></path></svg>`;

export default function MessageList({
  messages,
  isStreaming,
  onToggleSection,
  onCommitBatch,
  onApproveAction,
  committingId,
}: MessageListProps) {
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const handleContainerClick = (e: React.MouseEvent<HTMLElement>) => {
    const target = e.target as HTMLElement;
    const codeBtn = target.closest<HTMLButtonElement>("[data-copy-code]");
    if (codeBtn) {
      const encoded = codeBtn.getAttribute("data-copy-code") || "";
      const rawCode = decodeURIComponent(encoded);
      if (copyTextSafe(rawCode)) {
        codeBtn.innerHTML = CHECK_SVG_STRING;
        codeBtn.style.color = "var(--text-primary)";
        setTimeout(() => {
          codeBtn.innerHTML = CLIPBOARD_SVG_STRING;
          codeBtn.style.color = "";
        }, 1600);
      }
    }
  };

  const handleCopyMessage = (msgId: string, content: string) => {
    if (copyTextSafe(content)) {
      setCopiedId(msgId);
      setTimeout(() => {
        setCopiedId((cur) => (cur === msgId ? null : cur));
      }, 1600);
    }
  };

  return (
    <section
      id="messages"
      className="messages-wrap"
      aria-label="Conversation messages"
      aria-live="polite"
      onClick={handleContainerClick}
    >
      {messages.map((msg, idx) => {
        if (msg.role === "user") {
          return (
            <div key={msg.id} className="msg-user-row msg-enter">
              <div className="user-bubble">{msg.content}</div>
            </div>
          );
        }

        const isLastStreaming = isStreaming && idx === messages.length - 1;
        const hasThinkingText = Boolean(msg.thinking && msg.thinking.trim().length > 0);
        const showThinkingSection = Boolean(msg.isThinkingLive || hasThinkingText);
        const agentSteps = msg.agentSteps || [];
        const showAgentSection = Boolean(msg.isAgentLive || agentSteps.length > 0);
        const showInitialWaitOrb =
          isLastStreaming &&
          !showThinkingSection &&
          !showAgentSection &&
          !msg.content &&
          Boolean(msg.isWaitingFirstToken);

        const stepCountLabel =
          agentSteps.length === 1 ? "1 step" : `${agentSteps.length} steps`;

        return (
          <article key={msg.id} className="msg-assistant-article msg-enter">
            {showInitialWaitOrb && (
              <div className="trace-section">
                <div className="ai-liquid-shimmer" role="status" aria-live="polite">
                  <span className="ai-orb-wrap" aria-hidden="true">
                    <span className="ai-orb-aura" />
                    <span className="ai-orb-core" />
                  </span>
                  <span className="ai-shimmer-label">Thinking...</span>
                </div>
              </div>
            )}

            {showThinkingSection && (
              <div
                className={`trace-section thinking-section ${
                  msg.thinkingCollapsed && !msg.isThinkingLive ? "is-collapsed" : ""
                }`}
              >
                <div className="thinking-header-slot">
                  {msg.isThinkingLive ? (
                    <div className="ai-liquid-shimmer" role="status" aria-live="polite">
                      <span className="ai-orb-wrap" aria-hidden="true">
                        <span className="ai-orb-aura" />
                        <span className="ai-orb-core" />
                      </span>
                      <span className="ai-shimmer-label">Thinking...</span>
                    </div>
                  ) : (
                    <button
                      type="button"
                      className="trace-done-toggle"
                      aria-expanded={!msg.thinkingCollapsed}
                      onClick={() => onToggleSection(msg.id, "thinking")}
                    >
                      <ChevronSvg />
                      <span>Thought for {msg.thoughtSeconds || "1.0"}s</span>
                    </button>
                  )}
                </div>

                {hasThinkingText && (
                  <div className="trace-collapse-wrap">
                    <div className="trace-collapse-inner">
                      <div className="thinking-trace-body">
                        {msg.thinking}
                        {msg.isThinkingLive && (
                          <span className="stream-cursor is-muted" aria-hidden="true" />
                        )}
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}

            {showAgentSection && (
              <div
                className={`trace-section agent-section ${
                  msg.agentCollapsed && !msg.isAgentLive ? "is-collapsed" : ""
                }`}
              >
                <div className="agent-header-slot">
                  {msg.isAgentLive ? (
                    <div className="ai-agent-working" role="status" aria-live="polite">
                      <span className="ai-agent-emblem" aria-hidden="true">
                        <svg className="ai-agent-ring-svg" viewBox="0 0 20 20" fill="none">
                          <circle
                            cx="10"
                            cy="10"
                            r="8.2"
                            stroke="var(--agent-ring)"
                            strokeWidth="1.35"
                            strokeDasharray="6.5 4.2"
                            strokeLinecap="round"
                          />
                          <path
                            d="M10 1.8A8.2 8.2 0 0 1 17.8 7.6"
                            stroke="var(--agent-arc)"
                            strokeWidth="1.45"
                            strokeLinecap="round"
                          />
                        </svg>
                        <span className="ai-agent-orbit">
                          <span className="ai-agent-orbit-dot" />
                        </span>
                        <span className="ai-agent-core" />
                      </span>
                      <span className="ai-agent-status-label">
                        {msg.agentStatusBanner || "তথ্য যাচাই করা হচ্ছে..."}
                      </span>
                    </div>
                  ) : (
                    <button
                      type="button"
                      className="trace-done-toggle"
                      aria-expanded={!msg.agentCollapsed}
                      onClick={() => onToggleSection(msg.id, "agent")}
                    >
                      <ChevronSvg />
                      <svg width="13" height="13" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                        <circle
                          cx="8"
                          cy="8"
                          r="6.3"
                          stroke="currentColor"
                          strokeWidth="1.2"
                          strokeDasharray="3 2.5"
                          opacity="0.65"
                        />
                        <rect
                          x="5.6"
                          y="5.6"
                          width="4.8"
                          height="4.8"
                          rx="1"
                          transform="rotate(45 8 8)"
                          fill="currentColor"
                        />
                      </svg>
                      <span>
                        Agent · {stepCountLabel} · {msg.agentSeconds || "0.8"}s
                      </span>
                    </button>
                  )}
                </div>

                {agentSteps.length > 0 && (
                  <div className="trace-collapse-wrap">
                    <div className="trace-collapse-inner">
                      <div className="agent-timeline">
                        {agentSteps.map((step) => {
                          const isDone = step.status === "done";
                          return (
                            <div
                              key={step.id}
                              className={`agent-step ${isDone ? "is-done" : "is-running"}`}
                            >
                              <div className="agent-rail" aria-hidden="true">
                                <div className="agent-rail-node">
                                  {isDone ? (
                                    <span className="agent-node-done">
                                      <svg
                                        width="9"
                                        height="9"
                                        viewBox="0 0 16 16"
                                        fill="none"
                                        stroke="currentColor"
                                        strokeWidth="2.6"
                                        strokeLinecap="round"
                                        strokeLinejoin="round"
                                      >
                                        <path d="M3.2 8.4 6.5 11.7 13 4.5" />
                                      </svg>
                                    </span>
                                  ) : (
                                    <span className="agent-node-running" />
                                  )}
                                </div>
                                <div className="agent-rail-line" />
                              </div>

                              <div className="agent-step-main">
                                <div className="agent-step-head">
                                  <div className="agent-step-title-wrap">
                                    <span className="agent-tool-icon">
                                      <ToolIcon kind={step.tool} />
                                    </span>
                                    <span className="agent-step-title">{step.label}</span>
                                  </div>
                                  <span className="agent-step-duration">
                                    {step.durationText || (isDone ? "0.5s" : "0.0s")}
                                  </span>
                                </div>
                                {step.preview && (
                                  <div className="agent-step-detail">{step.preview}</div>
                                )}
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}

            {msg.pendingApproval && (
              msg.pendingApproval.status === "pending" || msg.pendingApproval.status === "approving" ? (
                <div className="approval-card msg-enter" role="region" aria-label="Permission request">
                  <div className="approval-card-head">
                    <span className="approval-badge">
                      <ToolIcon kind="verify" />
                      <span>Normal Mode · অনুমতি প্রয়োজন</span>
                    </span>
                    <code className="approval-tool-tag">{msg.pendingApproval.tool}</code>
                  </div>
                  <div className="approval-title">{msg.pendingApproval.title}</div>
                  {msg.pendingApproval.summary && (
                    <div className="approval-summary">{msg.pendingApproval.summary}</div>
                  )}
                  {msg.pendingApproval.details.length > 0 && (
                    <div className="approval-chips">
                      {msg.pendingApproval.details.map((d, dIdx) => (
                        <span key={dIdx} className="approval-chip">
                          {d}
                        </span>
                      ))}
                    </div>
                  )}
                  <div className="approval-actions">
                    <button
                      type="button"
                      className="approval-btn is-primary"
                      disabled={msg.pendingApproval.status === "approving"}
                      onClick={() =>
                        onApproveAction(msg.id, msg.pendingApproval!.approvalId, "approve")
                      }
                    >
                      {msg.pendingApproval.status === "approving" ? "চলছে..." : "অনুমতি দিন (Allow)"}
                    </button>
                    <button
                      type="button"
                      className="approval-btn is-secondary"
                      disabled={msg.pendingApproval.status === "approving"}
                      onClick={() =>
                        onApproveAction(msg.id, msg.pendingApproval!.approvalId, "approve_turbo")
                      }
                    >
                      সব চালান (Turbo)
                    </button>
                    <button
                      type="button"
                      className="approval-btn is-danger"
                      disabled={msg.pendingApproval.status === "approving"}
                      onClick={() =>
                        onApproveAction(msg.id, msg.pendingApproval!.approvalId, "reject")
                      }
                    >
                      বাতিল (Deny)
                    </button>
                  </div>
                </div>
              ) : (
                <div
                  className={`approval-resolved-pill ${
                    msg.pendingApproval.status === "approved" ? "is-approved" : "is-rejected"
                  }`}
                >
                  <span>
                    {msg.pendingApproval.status === "approved"
                      ? msg.pendingApproval.decision === "approve_turbo"
                        ? "✓ Turbo চালু করে অনুমোদিত"
                        : "✓ অনুমোদিত"
                      : "✕ বাতিল করা হয়েছে"}
                  </span>
                  <span className="approval-resolved-meta">· {msg.pendingApproval.title}</span>
                </div>
              )
            )}

            {msg.content && (
              <div
                className="assistant-prose"
                dangerouslySetInnerHTML={{
                  __html: renderMarkdown(msg.content, Boolean(msg.isAnswerStreaming && isLastStreaming)),
                }}
              />
            )}

            {msg.pendingCommitArgs && !isLastStreaming && (
              <button
                type="button"
                className="inv-commit-btn"
                disabled={Boolean(msg.commitDone) || committingId === msg.id || isStreaming}
                onClick={() => onCommitBatch(msg.id, msg.pendingCommitArgs!)}
              >
                {msg.commitDone
                  ? "সেভ সম্পন্ন হয়েছে"
                  : committingId === msg.id
                    ? "সেভ হচ্ছে..."
                    : "কনফার্ম ও সেভ করুন"}
              </button>
            )}

            {!isLastStreaming && msg.content && (
              <div className="msg-actions">
                <button
                  type="button"
                  aria-label="Copy message"
                  title={copiedId === msg.id ? "Copied" : "Copy"}
                  className="icon-btn is-muted msg-copy-btn"
                  style={copiedId === msg.id ? { color: "var(--text-primary)" } : undefined}
                  onClick={() => handleCopyMessage(msg.id, msg.content)}
                >
                  {copiedId === msg.id ? <CheckSvg /> : <ClipboardSvg />}
                </button>
              </div>
            )}
          </article>
        );
      })}
    </section>
  );
}
