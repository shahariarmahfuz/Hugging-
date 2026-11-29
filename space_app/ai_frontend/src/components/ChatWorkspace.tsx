"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import type {
  AgentTimelineStep,
  ChatTurnMessage,
  ConnectionSettings,
  Conversation,
  HealthResponse,
  PendingApprovalRequest,
  PermissionMode,
} from "@/types/chat";
import {
  commitDailyBatch,
  fetchHealth,
  streamChat,
  submitApprovalDecision,
  testMcpConnection,
} from "@/lib/api";
import {
  createId,
  DEFAULT_SETTINGS,
  loadActiveConversationId,
  loadConversations,
  loadSettings,
  normalizeAppBaseUrl,
  saveActiveConversationId,
  saveConversations,
  saveSettings,
} from "@/lib/storage";
import TopBar from "./TopBar";
import EmptyState from "./EmptyState";
import MessageList from "./MessageList";
import Composer from "./Composer";
import HistoryDrawer from "./HistoryDrawer";
import SettingsModal from "./SettingsModal";

function makeConciseTitle(text: string): string {
  const cleaned = text.trim().replace(/\s+/g, " ");
  return cleaned.length > 36 ? `${cleaned.slice(0, 36)}…` : cleaned;
}

export default function ChatWorkspace() {
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatTurnMessage[]>([]);
  const [inputValue, setInputValue] = useState<string>("");
  const [isStreaming, setIsStreaming] = useState<boolean>(false);
  const [committingId, setCommittingId] = useState<string | null>(null);

  const [drawerOpen, setDrawerOpen] = useState<boolean>(false);
  const [settingsOpen, setSettingsOpen] = useState<boolean>(false);
  const [settings, setSettings] = useState<ConnectionSettings>(DEFAULT_SETTINGS);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [mcpConnected, setMcpConnected] = useState<boolean>(true);
  const [showScrollBottom, setShowScrollBottom] = useState<boolean>(false);

  const scrollRef = useRef<HTMLDivElement | null>(null);
  const innerRef = useRef<HTMLDivElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  // Rock-solid Mono auto-scroll lock refs
  const autoFollowRef = useRef<boolean>(true);
  const scrollRafRef = useRef<number | null>(null);
  const isProgrammaticScrollRef = useRef<boolean>(false);
  const lastScrollTopRef = useRef<number>(0);
  const lastUserUpIntentRef = useRef<number>(0);
  const touchStartYRef = useRef<number | null>(null);
  const isStreamingRef = useRef<boolean>(false);
  isStreamingRef.current = isStreaming;

  const getDistanceFromBottom = useCallback(() => {
    const el = scrollRef.current;
    if (!el) return 0;
    return Math.max(0, el.scrollHeight - el.scrollTop - el.clientHeight);
  }, []);

  const updateScrollBottomBtn = useCallback(() => {
    const hasMsgs = messages.length > 0;
    setShowScrollBottom(hasMsgs && getDistanceFromBottom() > 48);
  }, [getDistanceFromBottom, messages.length]);

  const requestScrollLock = useCallback(() => {
    const el = scrollRef.current;
    if (!el) return;
    if (!autoFollowRef.current) {
      setShowScrollBottom(getDistanceFromBottom() > 48);
      return;
    }
    if (scrollRafRef.current !== null) return;
    scrollRafRef.current = requestAnimationFrame(() => {
      scrollRafRef.current = null;
      if (!autoFollowRef.current || !scrollRef.current) return;
      isProgrammaticScrollRef.current = true;
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
      lastScrollTopRef.current = scrollRef.current.scrollTop;
      setShowScrollBottom(false);
      requestAnimationFrame(() => {
        isProgrammaticScrollRef.current = false;
      });
    });
  }, [getDistanceFromBottom]);

  const forceJumpToBottom = useCallback((smooth = false) => {
    const el = scrollRef.current;
    if (!el) return;
    autoFollowRef.current = true;
    isProgrammaticScrollRef.current = true;
    if (smooth) {
      el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
      setTimeout(() => {
        isProgrammaticScrollRef.current = false;
        if (scrollRef.current) lastScrollTopRef.current = scrollRef.current.scrollTop;
        setShowScrollBottom(false);
      }, 260);
    } else {
      el.scrollTop = el.scrollHeight;
      lastScrollTopRef.current = el.scrollTop;
      setShowScrollBottom(false);
      requestAnimationFrame(() => {
        isProgrammaticScrollRef.current = false;
      });
    }
  }, []);

  // Apply theme to <html data-theme="..."> and <meta name="theme-color">
  useEffect(() => {
    document.documentElement.setAttribute("data-theme", settings.theme);
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute("content", settings.theme === "light" ? "#ffffff" : "#000000");
  }, [settings.theme]);

  // Mobile sticky-focus button blur fix + Escape handler
  useEffect(() => {
    const onDocClick = (e: MouseEvent) => {
      if (e.detail > 0) {
        const btn = (e.target as HTMLElement | null)?.closest("button");
        if (btn && typeof btn.blur === "function") btn.blur();
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setDrawerOpen(false);
        setSettingsOpen(false);
      }
    };
    document.addEventListener("click", onDocClick);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("click", onDocClick);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, []);

  // Auto-scroll ResizeObserver + wheel/touch upward intent listeners
  useEffect(() => {
    const scroller = scrollRef.current;
    const inner = innerRef.current;
    if (!scroller) return;

    const onWheel = (e: WheelEvent) => {
      if (e.deltaY < 0) {
        lastUserUpIntentRef.current = performance.now();
        if (getDistanceFromBottom() > 16) {
          autoFollowRef.current = false;
          setShowScrollBottom(true);
        }
      }
    };
    const onTouchStart = (e: TouchEvent) => {
      if (e.touches && e.touches.length > 0) touchStartYRef.current = e.touches[0].clientY;
    };
    const onTouchMove = (e: TouchEvent) => {
      if (touchStartYRef.current !== null && e.touches && e.touches.length > 0) {
        if (e.touches[0].clientY > touchStartYRef.current + 8) {
          lastUserUpIntentRef.current = performance.now();
          if (getDistanceFromBottom() > 16) {
            autoFollowRef.current = false;
            setShowScrollBottom(true);
          }
        }
      }
    };
    const onTouchEnd = () => {
      touchStartYRef.current = null;
    };
    const onScroll = () => {
      const dist = getDistanceFromBottom();
      const scrolledUp = scroller.scrollTop < lastScrollTopRef.current - 2;
      const recentUp = performance.now() - lastUserUpIntentRef.current < 280;
      if (!isProgrammaticScrollRef.current || recentUp) {
        if (dist > 48 && (scrolledUp || recentUp || !isStreamingRef.current)) {
          autoFollowRef.current = false;
        } else if (dist <= 24) {
          autoFollowRef.current = true;
        }
      }
      lastScrollTopRef.current = scroller.scrollTop;
      updateScrollBottomBtn();
    };

    scroller.addEventListener("wheel", onWheel, { passive: true });
    scroller.addEventListener("touchstart", onTouchStart, { passive: true });
    scroller.addEventListener("touchmove", onTouchMove, { passive: true });
    scroller.addEventListener("touchend", onTouchEnd, { passive: true });
    scroller.addEventListener("scroll", onScroll, { passive: true });

    let ro: ResizeObserver | null = null;
    if (typeof ResizeObserver !== "undefined" && inner) {
      ro = new ResizeObserver(() => {
        if (autoFollowRef.current) requestScrollLock();
        else updateScrollBottomBtn();
      });
      ro.observe(inner);
    }

    return () => {
      scroller.removeEventListener("wheel", onWheel);
      scroller.removeEventListener("touchstart", onTouchStart);
      scroller.removeEventListener("touchmove", onTouchMove);
      scroller.removeEventListener("touchend", onTouchEnd);
      scroller.removeEventListener("scroll", onScroll);
      ro?.disconnect();
    };
  }, [getDistanceFromBottom, requestScrollLock, updateScrollBottomBtn]);

  // Hydrate settings, stored sessions, and live /health
  useEffect(() => {
    const loadedSettings = loadSettings();
    const loadedConvs = loadConversations();
    const savedActive = loadActiveConversationId();
    setSettings(loadedSettings);
    setConversations(loadedConvs);

    if (savedActive && loadedConvs.some((c) => c.id === savedActive)) {
      const found = loadedConvs.find((c) => c.id === savedActive)!;
      setActiveId(found.id);
      setMessages(found.messages);
    }

    fetchHealth()
      .then((h) => {
        setHealth(h);
        const savedNorm = normalizeAppBaseUrl(loadedSettings.targetUrl);
        const defaultNorm = normalizeAppBaseUrl(h.default_target_app_url);
        const isCustomTarget = Boolean(savedNorm && (!defaultNorm || savedNorm !== defaultNorm));
        if (isCustomTarget) {
          setMcpConnected(false);
          testMcpConnection(loadedSettings)
            .then((res) => setMcpConnected(Boolean(res.ok)))
            .catch(() => setMcpConnected(false));
        } else {
          setMcpConnected(Boolean(h.mcp_connected));
        }
        if (!loadedSettings.targetUrl && h.default_target_app_url) {
          const updated = { ...loadedSettings, targetUrl: h.default_target_app_url };
          setSettings(updated);
          saveSettings(updated);
        }
      })
      .catch(() => {
        setMcpConnected(false);
      });
  }, []);

  useEffect(() => {
    if (autoFollowRef.current) requestScrollLock();
    else updateScrollBottomBtn();
  }, [messages, requestScrollLock, updateScrollBottomBtn]);

  // Tick live 0.1s duration timers for any currently running agent step
  useEffect(() => {
    if (!isStreaming) return;
    const timer = setInterval(() => {
      setMessages((prev) => {
        let changed = false;
        const next = prev.map((m) => {
          if (!m.isAgentLive || !m.agentSteps || m.agentSteps.length === 0) return m;
          const hasRunning = m.agentSteps.some((s) => s.status === "running" && s.startedAt);
          if (!hasRunning) return m;
          changed = true;
          return {
            ...m,
            agentSteps: m.agentSteps.map((s) =>
              s.status === "running" && s.startedAt
                ? { ...s, durationText: `${Math.max(0.1, (performance.now() - s.startedAt) / 1000).toFixed(1)}s` }
                : s,
            ),
          };
        });
        return changed ? next : prev;
      });
    }, 100);
    return () => clearInterval(timer);
  }, [isStreaming]);

  const persistActiveConversation = useCallback(
    (convId: string, convTitle: string, nextMessages: ChatTurnMessage[]) => {
      const now = new Date().toISOString();
      setConversations((prev) => {
        const existing = prev.find((c) => c.id === convId);
        const updated: Conversation = {
          id: convId,
          title: existing?.title || convTitle,
          createdAt: existing ? existing.createdAt : now,
          updatedAt: now,
          messages: nextMessages,
        };
        const rest = prev.filter((c) => c.id !== convId);
        const nextList = [updated, ...rest];
        saveConversations(nextList);
        return nextList;
      });
      saveActiveConversationId(convId);
    },
    [],
  );

  const startNewChat = useCallback(() => {
    if (isStreaming && abortRef.current) abortRef.current.abort();
    setActiveId(null);
    setMessages([]);
    autoFollowRef.current = true;
    saveActiveConversationId(null);
    setDrawerOpen(false);
  }, [isStreaming]);

  const selectConversation = useCallback(
    (id: string) => {
      if (isStreaming && abortRef.current) abortRef.current.abort();
      const found = conversations.find((c) => c.id === id);
      if (!found) return;
      setActiveId(found.id);
      setMessages(found.messages);
      autoFollowRef.current = true;
      saveActiveConversationId(found.id);
      setDrawerOpen(false);
      requestAnimationFrame(() => forceJumpToBottom(false));
    },
    [conversations, forceJumpToBottom, isStreaming],
  );

  const deleteConversation = useCallback(
    (id: string) => {
      const wasActive = activeId === id;
      if (wasActive && isStreaming && abortRef.current) abortRef.current.abort();
      setConversations((prev) => {
        const remaining = prev.filter((c) => c.id !== id);
        saveConversations(remaining);
        if (wasActive) {
          if (remaining.length > 0) {
            setActiveId(remaining[0].id);
            setMessages(remaining[0].messages);
            saveActiveConversationId(remaining[0].id);
          } else {
            setActiveId(null);
            setMessages([]);
            saveActiveConversationId(null);
          }
        }
        return remaining;
      });
    },
    [activeId, isStreaming],
  );

  const exportMarkdown = useCallback(() => {
    const activeConv = conversations.find((c) => c.id === activeId);
    const title = activeConv?.title || "next_egg_chat";
    const md = messages
      .map((m) => `### ${m.role === "user" ? "USER" : "NEXT EGG AI"}\n\n${m.content}`)
      .join("\n\n---\n\n");
    const blob = new Blob([md || "# Empty Chat"], { type: "text/markdown" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${title.replace(/[^a-z0-9\u0980-\u09ff-_]+/gi, "_")}.md`;
    a.click();
  }, [activeId, conversations, messages]);

  const toggleTheme = useCallback(() => {
    setSettings((prev) => {
      const next: ConnectionSettings = {
        ...prev,
        theme: prev.theme === "dark" ? "light" : "dark",
      };
      saveSettings(next);
      return next;
    });
  }, []);

  const sendMessage = useCallback(
    async (overrideText?: string) => {
      if (isStreaming) return;
      const text = (overrideText !== undefined ? overrideText : inputValue).trim();
      if (!text) return;

      if (overrideText === undefined) setInputValue("");
      autoFollowRef.current = true;

      const convId = activeId || createId("conv");
      const existingConv = conversations.find((c) => c.id === convId);
      const convTitle = existingConv?.title || makeConciseTitle(text);

      const userMsg: ChatTurnMessage = {
        id: createId("u"),
        role: "user",
        content: text,
        createdAt: new Date().toISOString(),
      };

      const aiMsgId = createId("a");
      const useThink = Boolean(settings.thinkingMode);

      const aiPlaceholder: ChatTurnMessage = {
        id: aiMsgId,
        role: "assistant",
        content: "",
        createdAt: new Date().toISOString(),
        thinking: "",
        thoughtSeconds: "0.0",
        thinkingCollapsed: false,
        agentSteps: [],
        agentStatusBanner: undefined,
        agentSeconds: "0.0",
        agentCollapsed: false,
        isThinkingLive: useThink,
        isAgentLive: false,
        isWaitingFirstToken: !useThink,
        isAnswerStreaming: false,
      };

      const historyPayload = [
        ...messages.slice(-16).map((m) => ({
          role: m.role,
          content: m.role === "assistant" ? m.historyContent || m.content : m.content,
        })),
        { role: "user" as const, content: text },
      ];

      const nextList = [...messages, userMsg, aiPlaceholder];
      setActiveId(convId);
      setMessages(nextList);
      setIsStreaming(true);

      const controller = new AbortController();
      abortRef.current = controller;

      const thinkingStart = performance.now();
      let thinkingFinalized = !useThink;
      let agentStart: number | null = null;
      let agentFinalized = false;

      let accThinking = "";
      let thoughtSeconds = "0.0";
      let thinkingCollapsed = false;
      let accAgentSteps: AgentTimelineStep[] = [];
      let agentBanner = "তথ্য যাচাই করা হচ্ছে...";
      let agentSeconds = "0.0";
      let accAnswer = "";
      const approvalBox: { current: PendingApprovalRequest | null } = { current: null };

      const updateAi = (updater: (m: ChatTurnMessage) => ChatTurnMessage) => {
        setMessages((prev) => prev.map((m) => (m.id === aiMsgId ? updater(m) : m)));
      };

      const finalizeThinking = () => {
        if (thinkingFinalized) return;
        thinkingFinalized = true;
        thoughtSeconds = Math.max(0.4, (performance.now() - thinkingStart) / 1000).toFixed(1);
        thinkingCollapsed = accThinking.trim().length > 0;
        updateAi((m) => ({
          ...m,
          thinking: accThinking.trim(),
          thoughtSeconds,
          thinkingCollapsed,
          isThinkingLive: false,
        }));
      };

      const finalizeAgent = () => {
        if (agentFinalized) return;
        agentFinalized = true;
        if (agentStart !== null) {
          agentSeconds = Math.max(0.3, (performance.now() - agentStart) / 1000).toFixed(1);
        }
        accAgentSteps = accAgentSteps.map((s) =>
          s.status === "done"
            ? s
            : {
                ...s,
                status: "done",
                durationText:
                  s.durationText ||
                  (s.startedAt
                    ? `${Math.max(0.1, (performance.now() - s.startedAt) / 1000).toFixed(1)}s`
                    : "0.4s"),
              },
        );
        updateAi((m) => ({
          ...m,
          agentSteps: accAgentSteps,
          agentSeconds,
          isAgentLive: false,
        }));
      };

      try {
        const finalPayload = await streamChat({
          messages: historyPayload,
          settings,
          maxNewTokens:
            text.length > 220
              ? Math.max(settings.maxNewTokens, 1536)
              : useThink
                ? Math.max(settings.maxNewTokens, 1024)
                : settings.maxNewTokens,
          signal: controller.signal,
          onEvent: (ev) => {
            if (ev.type === "thought" && ev.delta) {
              accThinking += ev.delta;
              updateAi((m) => ({
                ...m,
                thinking: accThinking,
                isThinkingLive: true,
                isWaitingFirstToken: false,
              }));
            } else if (ev.type === "thought_done") {
              finalizeThinking();
            } else if (ev.type === "agent_step") {
              if (!thinkingFinalized) finalizeThinking();
              if (agentStart === null) agentStart = performance.now();
              if (ev.statusBanner) agentBanner = ev.statusBanner;

              const now = performance.now();
              const idx = accAgentSteps.findIndex((s) => s.id === ev.id);
              if (ev.status === "running") {
                const runningStep: AgentTimelineStep = {
                  id: ev.id,
                  status: "running",
                  statusBanner: ev.statusBanner,
                  label: ev.label,
                  tool: ev.tool,
                  durationText: "0.0s",
                  startedAt: now,
                };
                if (idx >= 0) {
                  accAgentSteps = accAgentSteps.map((s, i) => (i === idx ? runningStep : s));
                } else {
                  accAgentSteps = [...accAgentSteps, runningStep];
                }
              } else {
                const prevStep = idx >= 0 ? accAgentSteps[idx] : undefined;
                const dur = prevStep?.startedAt
                  ? `${Math.max(0.1, (now - prevStep.startedAt) / 1000).toFixed(1)}s`
                  : "0.4s";
                const doneStep: AgentTimelineStep = {
                  ...(prevStep || {}),
                  id: ev.id,
                  status: "done",
                  statusBanner: ev.statusBanner,
                  label: ev.label,
                  tool: ev.tool,
                  preview: ev.preview || prevStep?.preview || "",
                  durationText: dur,
                };
                if (idx >= 0) {
                  accAgentSteps = accAgentSteps.map((s, i) => (i === idx ? doneStep : s));
                } else {
                  accAgentSteps = [...accAgentSteps, doneStep];
                }
              }

              updateAi((m) => ({
                ...m,
                agentSteps: accAgentSteps,
                agentStatusBanner: agentBanner,
                isAgentLive: true,
                isWaitingFirstToken: false,
              }));
            } else if (ev.type === "answer_delta" && ev.delta) {
              if (!thinkingFinalized) finalizeThinking();
              if (!agentFinalized && accAgentSteps.length > 0) finalizeAgent();
              accAnswer += ev.delta;
              updateAi((m) => ({
                ...m,
                content: accAnswer,
                isWaitingFirstToken: false,
                isAnswerStreaming: true,
              }));
            } else if (ev.type === "approval_required") {
              if (!thinkingFinalized) finalizeThinking();
              const nextAp: PendingApprovalRequest = {
                approvalId: ev.approval_id,
                stepId: ev.step_id,
                tool: ev.tool,
                title: ev.title,
                summary: ev.summary,
                details: ev.details || [],
                arguments: ev.arguments || {},
                status: "pending",
              };
              approvalBox.current = nextAp;
              updateAi((m) => ({
                ...m,
                pendingApproval: nextAp,
                agentStatusBanner: "পারমিশনের জন্য অপেক্ষমাণ...",
                isAgentLive: true,
                isWaitingFirstToken: false,
              }));
              requestAnimationFrame(() => forceJumpToBottom(true));
            } else if (ev.type === "approval_resolved") {
              const curAp = approvalBox.current;
              if (curAp && curAp.approvalId === ev.approval_id) {
                approvalBox.current = {
                  ...curAp,
                  status: ev.approved ? "approved" : "rejected",
                  decision: ev.decision,
                };
              }
              const resolvedAp = approvalBox.current;
              updateAi((m) => ({
                ...m,
                pendingApproval: resolvedAp,
                agentStatusBanner: ev.approved ? "অনুমোদিত — কাজ চলছে..." : "কাজটি বাতিল করা হয়েছে",
              }));
            } else if (ev.type === "error") {
              throw new Error(ev.detail || "Streaming error");
            }
          },
        });

        finalizeThinking();
        finalizeAgent();

        let finalContent = accAnswer.trim();
        let historyContent: string | undefined;
        let pendingCommitArgs: Record<string, unknown> | null = null;

        if (finalPayload) {
          const cleanReply = (finalPayload.reply || "")
            .replace(/<\|channel>thought[\s\S]*?<channel\|>/g, "")
            .replace(/<think>[\s\S]*?<\/think>/g, "")
            .trim();
          const bestBody = finalPayload.summary_bn || finalContent || cleanReply || "(খালি উত্তর)";
          finalContent = bestBody;
          historyContent =
            finalPayload.history_content || finalPayload.summary_bn || cleanReply || bestBody;
          pendingCommitArgs = finalPayload.pending_commit_args || null;
        } else if (!finalContent) {
          finalContent = "উত্তর পাওয়া যায়নি।";
        }

        const finalizedAi: ChatTurnMessage = {
          id: aiMsgId,
          role: "assistant",
          content: finalContent,
          historyContent,
          createdAt: new Date().toISOString(),
          thinking: accThinking.trim() || undefined,
          thoughtSeconds: accThinking.trim() ? thoughtSeconds : undefined,
          thinkingCollapsed: accThinking.trim() ? true : undefined,
          agentSteps: accAgentSteps.length > 0 ? accAgentSteps : undefined,
          agentSeconds: accAgentSteps.length > 0 ? agentSeconds : undefined,
          agentCollapsed: false,
          isThinkingLive: false,
          isAgentLive: false,
          isWaitingFirstToken: false,
          isAnswerStreaming: false,
          pendingApproval: approvalBox.current,
          pendingCommitArgs,
        };

        const savedMessages = [...messages, userMsg, finalizedAi];
        setMessages(savedMessages);
        persistActiveConversation(convId, convTitle, savedMessages);
      } catch (err) {
        finalizeThinking();
        finalizeAgent();
        const isAbort = err instanceof Error && err.name === "AbortError";
        const fallbackBody = isAbort
          ? accAnswer.trim() || "উত্তর তৈরি থামানো হয়েছে।"
          : `এরর: ${err instanceof Error ? err.message : String(err)}`;
        const errApproval = approvalBox.current;
        const errMsg: ChatTurnMessage = {
          id: aiMsgId,
          role: "assistant",
          content: fallbackBody,
          createdAt: new Date().toISOString(),
          thinking: accThinking.trim() || undefined,
          thoughtSeconds: accThinking.trim() ? thoughtSeconds : undefined,
          thinkingCollapsed: accThinking.trim() ? true : undefined,
          agentSteps: accAgentSteps.length > 0 ? accAgentSteps : undefined,
          agentSeconds: accAgentSteps.length > 0 ? agentSeconds : undefined,
          agentCollapsed: false,
          isThinkingLive: false,
          isAgentLive: false,
          isWaitingFirstToken: false,
          isAnswerStreaming: false,
          pendingApproval:
            errApproval && (errApproval.status === "approved" || errApproval.status === "rejected")
              ? errApproval
              : null,
        };
        const savedMessages = [...messages, userMsg, errMsg];
        setMessages(savedMessages);
        persistActiveConversation(convId, convTitle, savedMessages);
      } finally {
        setIsStreaming(false);
        abortRef.current = null;
      }
    },
    [activeId, conversations, inputValue, isStreaming, messages, persistActiveConversation, settings],
  );

  const handleToggleSection = useCallback(
    (msgId: string, kind: "thinking" | "agent") => {
      setMessages((prev) => {
        const next = prev.map((m) => {
          if (m.id !== msgId) return m;
          if (kind === "thinking") return { ...m, thinkingCollapsed: !m.thinkingCollapsed };
          return { ...m, agentCollapsed: !m.agentCollapsed };
        });
        if (activeId) {
          const conv = conversations.find((c) => c.id === activeId);
          persistActiveConversation(activeId, conv?.title || "New chat", next);
        }
        return next;
      });
    },
    [activeId, conversations, persistActiveConversation],
  );

  const handleCommitBatch = useCallback(
    async (msgId: string, args: Record<string, unknown>) => {
      if (isStreaming || committingId) return;
      setCommittingId(msgId);
      try {
        const res = await commitDailyBatch(args, settings);
        const replyMsg: ChatTurnMessage = {
          id: createId("a"),
          role: "assistant",
          content: res.summary_bn || (res.ok ? "সেভ সম্পন্ন হয়েছে।" : "সেভ ব্যর্থ হয়েছে।"),
          historyContent: res.ok
            ? JSON.stringify({ tool: "commit_daily_batch", arguments: res.arguments || args })
            : undefined,
          createdAt: new Date().toISOString(),
        };

        setMessages((prev) => {
          const updated = prev.map((m) =>
            m.id === msgId ? { ...m, commitDone: res.ok ? true : m.commitDone } : m,
          );
          const next = [...updated, replyMsg];
          if (activeId) {
            const conv = conversations.find((c) => c.id === activeId);
            persistActiveConversation(activeId, conv?.title || "New chat", next);
          }
          return next;
        });
      } finally {
        setCommittingId(null);
      }
    },
    [activeId, committingId, conversations, isStreaming, persistActiveConversation, settings],
  );

  const handleSetPermissionMode = useCallback((mode: PermissionMode) => {
    setSettings((prev) => {
      const next: ConnectionSettings = { ...prev, permissionMode: mode };
      saveSettings(next);
      return next;
    });
  }, []);

  const handleApproveAction = useCallback(
    async (
      msgId: string,
      approvalId: string,
      decision: "approve" | "approve_turn" | "approve_turbo" | "reject",
    ) => {
      setMessages((prev) =>
        prev.map((m) =>
          m.id === msgId && m.pendingApproval?.approvalId === approvalId
            ? { ...m, pendingApproval: { ...m.pendingApproval, status: "approving" } }
            : m,
        ),
      );
      if (decision === "approve_turbo") {
        handleSetPermissionMode("turbo");
      }
      try {
        await submitApprovalDecision(approvalId, decision);
      } catch (err) {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === msgId && m.pendingApproval?.approvalId === approvalId
              ? {
                  ...m,
                  pendingApproval: {
                    ...m.pendingApproval,
                    status: "rejected",
                    summary: `${m.pendingApproval.summary} (${err instanceof Error ? err.message : "Expired"})`,
                  },
                }
              : m,
          ),
        );
      }
    },
    [handleSetPermissionMode],
  );

  return (
    <div className="app-shell">
      <HistoryDrawer
        open={drawerOpen}
        conversations={conversations}
        activeId={activeId}
        theme={settings.theme}
        mcpConnected={mcpConnected}
        canExport={messages.length > 0}
        onClose={() => setDrawerOpen(false)}
        onNewChat={startNewChat}
        onSelectConversation={selectConversation}
        onDeleteConversation={deleteConversation}
        onOpenSettings={() => setSettingsOpen(true)}
        onExportChat={exportMarkdown}
        onToggleTheme={toggleTheme}
      />

      <TopBar
        theme={settings.theme}
        drawerOpen={drawerOpen}
        onOpenDrawer={() => setDrawerOpen(true)}
        onNewChat={startNewChat}
        onToggleTheme={toggleTheme}
      />

      <main id="chat-scroll" ref={scrollRef}>
        <div id="chat-inner" ref={innerRef}>
          {messages.length === 0 ? (
            <EmptyState onSelectPrompt={(prompt) => sendMessage(prompt)} />
          ) : (
            <MessageList
              messages={messages}
              isStreaming={isStreaming}
              onToggleSection={handleToggleSection}
              onCommitBatch={handleCommitBatch}
              onApproveAction={handleApproveAction}
              committingId={committingId}
            />
          )}
        </div>
      </main>

      <Composer
        value={inputValue}
        onChange={setInputValue}
        onSend={() => sendMessage()}
        onStop={() => abortRef.current?.abort()}
        isStreaming={isStreaming}
        thinkingMode={settings.thinkingMode}
        onToggleThinking={() => {
          setSettings((prev) => {
            const next = { ...prev, thinkingMode: !prev.thinkingMode };
            saveSettings(next);
            return next;
          });
        }}
        agentMode={settings.agentMode}
        onToggleAgent={() => {
          setSettings((prev) => {
            const next = { ...prev, agentMode: !prev.agentMode };
            saveSettings(next);
            return next;
          });
        }}
        permissionMode={settings.permissionMode}
        onTogglePermissionMode={() =>
          handleSetPermissionMode(settings.permissionMode === "turbo" ? "normal" : "turbo")
        }
        onSetPermissionMode={handleSetPermissionMode}
        showScrollBottom={showScrollBottom}
        onScrollToBottom={() => forceJumpToBottom(!isStreaming)}
        onNewChat={startNewChat}
        onOpenSettings={() => setSettingsOpen(true)}
        onDeleteChat={() => {
          if (activeId) deleteConversation(activeId);
          else startNewChat();
        }}
      />

      <SettingsModal
        open={settingsOpen}
        settings={settings}
        health={health}
        mcpConnected={mcpConnected}
        onClose={() => setSettingsOpen(false)}
        onSave={(next, connected) => {
          setSettings(next);
          saveSettings(next);
          if (connected !== undefined) setMcpConnected(connected);
        }}
      />
    </div>
  );
}
