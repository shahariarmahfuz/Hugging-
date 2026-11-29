"use client";

import { useEffect, useRef } from "react";
import type { PermissionMode } from "@/types/chat";

interface SlashCommand {
  key: string;
  desc: string;
  action?: "new" | "settings" | "clear" | "turbo" | "normal";
  insert?: string;
}

const SLASH_COMMANDS: SlashCommand[] = [
  { key: "/new", desc: "নতুন চ্যাট শুরু করুন", action: "new" },
  { key: "/turbo", desc: "Turbo Mode চালু করুন (পারমিশন ছাড়াই অটো চলবে)", action: "turbo" },
  { key: "/normal", desc: "Normal Mode চালু করুন (কাজের আগে পারমিশন চাইবে)", action: "normal" },
  { key: "/settings", desc: "MCP ও AI সেটিংস খুলুন", action: "settings" },
  { key: "/clear", desc: "বর্তমান চ্যাট মুছে ফেলুন", action: "clear" },
  { key: "/cash", desc: "আজকের ক্যাশ ইন হ্যান্ড দেখুন", insert: "আজকে হাতে নগদ (Cash in Hand) কত টাকা আছে?" },
  { key: "/stock", desc: "আজকের ডিমের স্টক রিপোর্ট", insert: "আজকের ডিমের স্টক রিপোর্ট দেখাও" },
  { key: "/expense", desc: "আজকের খরচের তালিকা", insert: "আজকে কি কোনো খরচ অ্যাড করা আছে?" },
];

interface ComposerProps {
  value: string;
  onChange: (next: string) => void;
  onSend: () => void;
  onStop: () => void;
  isStreaming: boolean;
  thinkingMode: boolean;
  onToggleThinking: () => void;
  agentMode: boolean;
  onToggleAgent: () => void;
  permissionMode: PermissionMode;
  onTogglePermissionMode: () => void;
  onSetPermissionMode: (mode: PermissionMode) => void;
  showScrollBottom: boolean;
  onScrollToBottom: () => void;
  onNewChat: () => void;
  onOpenSettings: () => void;
  onDeleteChat: () => void;
}

export default function Composer({
  value,
  onChange,
  onSend,
  onStop,
  isStreaming,
  thinkingMode,
  onToggleThinking,
  agentMode,
  onToggleAgent,
  permissionMode,
  onTogglePermissionMode,
  onSetPermissionMode,
  showScrollBottom,
  onScrollToBottom,
  onNewChat,
  onOpenSettings,
  onDeleteChat,
}: ComposerProps) {
  const inputRef = useRef<HTMLTextAreaElement | null>(null);

  useEffect(() => {
    const el = inputRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  }, [value]);

  const trimmedLower = value.trim().toLowerCase();
  const matchingCommands = value.startsWith("/")
    ? SLASH_COMMANDS.filter((c) => c.key.startsWith(trimmedLower))
    : [];

  const runCommand = (cmd: SlashCommand) => {
    if (cmd.action === "new") {
      onChange("");
      onNewChat();
    } else if (cmd.action === "turbo") {
      onChange("");
      onSetPermissionMode("turbo");
    } else if (cmd.action === "normal") {
      onChange("");
      onSetPermissionMode("normal");
    } else if (cmd.action === "settings") {
      onChange("");
      onOpenSettings();
    } else if (cmd.action === "clear") {
      onChange("");
      onDeleteChat();
    } else if (cmd.insert) {
      onChange(cmd.insert);
      inputRef.current?.focus();
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    const isDesktopPointer =
      typeof window !== "undefined" &&
      window.matchMedia("(hover: hover) and (pointer: fine)").matches;
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing && isDesktopPointer) {
      e.preventDefault();
      if (isStreaming) return;
      const exact = SLASH_COMMANDS.find((c) => c.key === trimmedLower && c.action);
      if (exact) {
        runCommand(exact);
        return;
      }
      if (value.trim()) onSend();
    }
  };

  const hasText = value.trim().length > 0;

  return (
    <footer className="composer-dock">
      <div className="scroll-bottom-anchor">
        <button
          type="button"
          aria-label="Scroll to bottom"
          title="Scroll to bottom"
          className={`scroll-bottom-btn ${showScrollBottom ? "is-visible" : ""}`}
          onClick={onScrollToBottom}
        >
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
            <path d="M12 5v14" />
            <path d="m19 12-7 7-7-7" />
          </svg>
        </button>
      </div>

      <div className="composer-container">
        {matchingCommands.length > 0 && (
          <div className="command-popup">
            {matchingCommands.map((cmd) => (
              <button
                key={cmd.key}
                type="button"
                className="popup-item"
                onClick={() => runCommand(cmd)}
              >
                <span className="popup-cmd">{cmd.key}</span>
                <span className="popup-item-sub">{cmd.desc}</span>
              </button>
            ))}
          </div>
        )}

        <form
          className="composer-pill"
          onSubmit={(e) => {
            e.preventDefault();
            if (isStreaming) {
              onStop();
              return;
            }
            const exact = SLASH_COMMANDS.find((c) => c.key === trimmedLower && c.action);
            if (exact) {
              runCommand(exact);
              return;
            }
            if (hasText) onSend();
          }}
        >
          <label htmlFor="messageInput" className="sr-only">
            Ask anything
          </label>
          <textarea
            id="messageInput"
            ref={inputRef}
            rows={1}
            value={value}
            placeholder="Ask anything... / যেকোনো কিছু জিজ্ঞাসা করুন..."
            autoComplete="off"
            className="composer-textarea"
            onChange={(e) => onChange(e.target.value)}
            onKeyDown={handleKeyDown}
          />

          <div className="composer-bottom-bar">
            <div className="composer-pills-left">
              <button
                type="button"
                aria-pressed={thinkingMode}
                title="Toggle Thinking process"
                className="mode-pill"
                onClick={onToggleThinking}
              >
                <svg width="13" height="13" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                  <circle
                    cx="8"
                    cy="8"
                    r="6.2"
                    stroke="currentColor"
                    strokeWidth="1.3"
                    opacity="0.45"
                  />
                  <circle cx="8" cy="8" r="3.4" fill="currentColor" />
                </svg>
                <span>Think</span>
              </button>

              <button
                type="button"
                aria-pressed={agentMode}
                title={
                  agentMode
                    ? "Agent মোড চালু — লাইভ ডাটাবেজ ও হিসাবের টুল চলবে (বন্ধ করতে ক্লিক করুন)"
                    : "Agent মোড বন্ধ — লাইভ ডাটাবেজ চেক করতে এটি চালু করুন"
                }
                className="mode-pill"
                onClick={onToggleAgent}
              >
                <svg width="13" height="13" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                  <rect
                    x="5.2"
                    y="5.2"
                    width="5.6"
                    height="5.6"
                    rx="1.2"
                    transform="rotate(45 8 8)"
                    fill="currentColor"
                  />
                  <circle cx="13" cy="3" r="1.5" fill="currentColor" />
                  <circle cx="3" cy="13" r="1.3" fill="currentColor" opacity="0.6" />
                </svg>
                <span>Agent</span>
              </button>

              <button
                type="button"
                aria-pressed={permissionMode === "turbo"}
                title={
                  permissionMode === "turbo"
                    ? "Turbo Mode চালু — কোনো পারমিশন ছাড়াই সব প্রসেস অটো চলবে (Normal Mode করতে ক্লিক করুন)"
                    : "Normal Mode চালু — ডাটা পরিবর্তনের আগে পারমিশন চাইবে (Turbo Mode করতে ক্লিক করুন)"
                }
                className="mode-pill"
                onClick={onTogglePermissionMode}
              >
                {permissionMode === "turbo" ? (
                  <svg
                    width="13"
                    height="13"
                    viewBox="0 0 24 24"
                    fill="currentColor"
                    aria-hidden="true"
                  >
                    <path d="M13 2 4 14h7l-1 8 10-12h-7l0-8z" />
                  </svg>
                ) : (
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
                  </svg>
                )}
                <span>{permissionMode === "turbo" ? "Turbo" : "Normal"}</span>
              </button>
            </div>

            <button
              type={isStreaming ? "button" : "submit"}
              disabled={!isStreaming && !hasText}
              aria-label={isStreaming ? "Stop generating" : "Send message"}
              title={isStreaming ? "Stop" : "Send"}
              className="send-circle-btn"
              onClick={isStreaming ? onStop : undefined}
            >
              {isStreaming ? (
                <svg width="12" height="12" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true">
                  <rect x="2.5" y="2.5" width="11" height="11" rx="2.2" />
                </svg>
              ) : (
                <svg
                  width="16"
                  height="16"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2.4"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <path d="M12 19V5" />
                  <path d="m5 12 7-7 7 7" />
                </svg>
              )}
            </button>
          </div>
        </form>
      </div>
    </footer>
  );
}
