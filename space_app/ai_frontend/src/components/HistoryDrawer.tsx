"use client";

import { useEffect, useRef, useState } from "react";
import type { Conversation } from "@/types/chat";

interface HistoryDrawerProps {
  open: boolean;
  conversations: Conversation[];
  activeId: string | null;
  theme: "dark" | "light";
  mcpConnected: boolean;
  canExport: boolean;
  onClose: () => void;
  onNewChat: () => void;
  onSelectConversation: (id: string) => void;
  onDeleteConversation: (id: string) => void;
  onOpenSettings: () => void;
  onExportChat: () => void;
  onToggleTheme: () => void;
}

export default function HistoryDrawer({
  open,
  conversations,
  activeId,
  theme,
  mcpConnected,
  canExport,
  onClose,
  onNewChat,
  onSelectConversation,
  onDeleteConversation,
  onOpenSettings,
  onExportChat,
  onToggleTheme,
}: HistoryDrawerProps) {
  const [searchOpen, setSearchOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const searchInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (searchOpen) {
      searchInputRef.current?.focus();
    }
  }, [searchOpen]);

  const query = searchQuery.trim().toLowerCase();
  const filtered = query
    ? conversations.filter((c) => {
        const inTitle = (c.title || "").toLowerCase().includes(query);
        const inMsgs = c.messages.some((m) => (m.content || "").toLowerCase().includes(query));
        return inTitle || inMsgs;
      })
    : conversations;

  const isLight = theme === "light";

  return (
    <>
      <div
        className={`drawer-backdrop ${open ? "is-open" : ""}`}
        aria-hidden={!open}
        onClick={onClose}
      />

      <aside
        id="menuDrawer"
        className={`drawer-panel ${open ? "is-open" : ""}`}
        role="dialog"
        aria-modal="true"
        aria-label="Sidebar navigation"
        aria-hidden={!open}
      >
        <div className="drawer-header-bar">
          <span className="brand-wordmark">Next Egg AI</span>
          <div className="drawer-header-actions">
            <button
              type="button"
              aria-label="Search chats"
              title="Search"
              aria-expanded={searchOpen}
              className="icon-btn is-muted"
              onClick={() => {
                setSearchOpen((prev) => {
                  const next = !prev;
                  if (!next) setSearchQuery("");
                  return next;
                });
              }}
            >
              <svg
                width="18"
                height="18"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.8"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <circle cx="11" cy="11" r="7.5" />
                <path d="m20 20-3.8-3.8" />
              </svg>
            </button>

            <button
              type="button"
              aria-label="Close sidebar"
              title="Close sidebar"
              className="icon-btn is-muted"
              onClick={onClose}
            >
              <svg
                width="19"
                height="19"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.75"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <rect x="3" y="4" width="18" height="16" rx="3" />
                <line x1="9" y1="4" x2="9" y2="20" />
              </svg>
            </button>
          </div>
        </div>

        {searchOpen && (
          <div className="sidebar-search-wrap">
            <div className="sidebar-search-box">
              <span className="sidebar-search-ico" aria-hidden="true">
                <svg
                  width="15"
                  height="15"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                >
                  <circle cx="11" cy="11" r="7.5" />
                  <path d="m20 20-3.8-3.8" />
                </svg>
              </span>
              <input
                ref={searchInputRef}
                type="text"
                value={searchQuery}
                placeholder="Search chats..."
                autoComplete="off"
                className="sidebar-search-input"
                onChange={(e) => setSearchQuery(e.target.value)}
              />
              {searchQuery && (
                <button
                  type="button"
                  aria-label="Clear search"
                  className="sidebar-search-clear"
                  onClick={() => {
                    setSearchQuery("");
                    searchInputRef.current?.focus();
                  }}
                >
                  <svg
                    width="14"
                    height="14"
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="2"
                    strokeLinecap="round"
                    aria-hidden="true"
                  >
                    <path d="M18 6 6 18M6 6l12 12" />
                  </svg>
                </button>
              )}
            </div>
          </div>
        )}

        <div className="drawer-new-wrap">
          <button type="button" className="sidebar-row-btn" onClick={onNewChat}>
            <svg
              width="18"
              height="18"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.75"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <path d="M12 3H5a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7" />
              <path d="M18.375 2.625a1 1 0 0 1 3 3l-9.013 9.014a2 2 0 0 1-.853.505l-2.873.84a.5.5 0 0 1-.62-.62l.84-2.873a2 2 0 0 1 .506-.852z" />
            </svg>
            <span>New chat</span>
          </button>
        </div>

        <div className="drawer-recents-wrap">
          <div className="drawer-recents-label">Recents</div>
          <div className="drawer-recents-list" role="list">
            {filtered.length === 0 ? (
              <div className="drawer-empty-note">
                {query ? "No matching chats" : "No recent chats"}
              </div>
            ) : (
              filtered.map((conv) => (
                <div
                  key={conv.id}
                  role="listitem"
                  className={`recent-chat-row ${conv.id === activeId ? "is-active" : ""}`}
                >
                  <button
                    type="button"
                    className="recent-title-btn"
                    onClick={() => {
                      onSelectConversation(conv.id);
                      onClose();
                    }}
                  >
                    {conv.title || "New chat"}
                  </button>
                  <button
                    type="button"
                    aria-label="Delete chat"
                    title="Delete"
                    className="recent-delete-btn"
                    onClick={(e) => {
                      e.stopPropagation();
                      onDeleteConversation(conv.id);
                    }}
                  >
                    <svg
                      width="15"
                      height="15"
                      viewBox="0 0 24 24"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="1.75"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      aria-hidden="true"
                    >
                      <path d="M3 6h18" />
                      <path d="M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6" />
                      <path d="M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2" />
                    </svg>
                  </button>
                </div>
              ))
            )}
          </div>
        </div>

        <div className="drawer-footer-bar">
          <button
            type="button"
            className="sidebar-row-btn"
            onClick={() => {
              onClose();
              onOpenSettings();
            }}
          >
            <svg
              width="18"
              height="18"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.75"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <line x1="4" y1="21" x2="4" y2="14" />
              <line x1="4" y1="10" x2="4" y2="3" />
              <line x1="12" y1="21" x2="12" y2="12" />
              <line x1="12" y1="8" x2="12" y2="3" />
              <line x1="20" y1="21" x2="20" y2="16" />
              <line x1="20" y1="12" x2="20" y2="3" />
              <line x1="2" y1="14" x2="6" y2="14" />
              <line x1="10" y1="8" x2="14" y2="8" />
              <line x1="18" y1="16" x2="22" y2="16" />
            </svg>
            <span>MCP সেটিংস</span>
            <span className="sidebar-row-sub">{mcpConnected ? "সংযুক্ত" : "অফলাইন"}</span>
          </button>

          {canExport && (
            <button
              type="button"
              className="sidebar-row-btn"
              onClick={() => {
                onClose();
                onExportChat();
              }}
            >
              <svg
                width="18"
                height="18"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.75"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                <polyline points="7 10 12 15 17 10" />
                <line x1="12" y1="15" x2="12" y2="3" />
              </svg>
              <span>Markdown এক্সপোর্ট</span>
            </button>
          )}

          <button type="button" className="sidebar-row-btn" onClick={onToggleTheme}>
            {isLight ? (
              <svg
                width="18"
                height="18"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.75"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z" />
              </svg>
            ) : (
              <svg
                width="18"
                height="18"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.75"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <circle cx="12" cy="12" r="4" />
                <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41" />
              </svg>
            )}
            <span>{isLight ? "Dark mode" : "Light mode"}</span>
          </button>
        </div>
      </aside>
    </>
  );
}
