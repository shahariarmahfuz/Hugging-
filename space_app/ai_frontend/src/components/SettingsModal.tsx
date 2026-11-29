"use client";

import { useEffect, useState } from "react";
import type { ConnectionSettings, HealthResponse } from "@/types/chat";
import { testMcpConnection } from "@/lib/api";
import { isPlaceholderMcpKey, normalizeAppBaseUrl, parseMcpConfigJson } from "@/lib/storage";

interface SettingsModalProps {
  open: boolean;
  settings: ConnectionSettings;
  health: HealthResponse | null;
  mcpConnected: boolean;
  onClose: () => void;
  onSave: (next: ConnectionSettings, connected?: boolean) => void;
}

export default function SettingsModal({
  open,
  settings,
  health,
  mcpConnected,
  onClose,
  onSave,
}: SettingsModalProps) {
  const [draft, setDraft] = useState<ConnectionSettings>(settings);
  const [testing, setTesting] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string>("");

  useEffect(() => {
    if (open) {
      setDraft(settings);
      setStatusMsg("");
    }
  }, [open, settings]);

  if (!open) return null;

  const cleanAppUrl = draft.targetUrl.trim().replace(/\/+$/, "").replace(/\/api\/v1(\/mcp)?$/i, "");
  const showAppLink = /^https?:\/\//i.test(cleanAppUrl);
  const defaultNorm = normalizeAppBaseUrl(health?.default_target_app_url);
  const draftNorm = normalizeAppBaseUrl(draft.targetUrl);
  const savedNorm = normalizeAppBaseUrl(settings.targetUrl);
  const isCustomTarget = Boolean(draftNorm && (!defaultNorm || draftNorm !== defaultNorm));
  const isCustomVerified =
    isCustomTarget &&
    mcpConnected &&
    draftNorm === savedNorm &&
    draft.mcpApiKey.trim() === settings.mcpApiKey.trim();

  const handleMcpJsonChange = (val: string) => {
    const parsed = parseMcpConfigJson(val);
    setDraft((prev) => ({
      ...prev,
      mcpConfigJson: val,
      targetUrl: parsed.targetUrl || prev.targetUrl,
      mcpApiKey: parsed.mcpApiKey || prev.mcpApiKey,
    }));
    if (parsed.placeholderKeyDetected) {
      setStatusMsg("⚠️ কনফিগে ডামি কী (<YOUR_MCP_KEY>) আছে — নিচের ঘরে আপনার আসল egg_mcp_... কী দিন।");
    } else if (parsed.targetUrl || parsed.mcpApiKey) {
      setStatusMsg("কনফিগ থেকে URL ও কী অটো নেওয়া হয়েছে — নিচে 'সংযোগ যাচাই ও সেভ করুন' চাপুন।");
    }
  };

  const handleSaveOnly = () => {
    const connChanged =
      draftNorm !== savedNorm ||
      draft.mcpApiKey.trim() !== settings.mcpApiKey.trim() ||
      draft.mcpConfigJson.trim() !== settings.mcpConfigJson.trim();
    onSave(draft, connChanged ? false : undefined);
    onClose();
  };

  const handleSaveAndTest = async () => {
    if (isPlaceholderMcpKey(draft.mcpApiKey)) {
      setStatusMsg("সংযোগ ব্যর্থ: ডামি কী (<YOUR_MCP_KEY>) কাজ করবে না — Next Egg অ্যাপ থেকে আসল egg_mcp_... কী দিন।");
      return;
    }
    setTesting(true);
    setStatusMsg("টার্গেট সার্ভারের সাথে সংযোগ যাচাই হচ্ছে...");
    try {
      const res = await testMcpConnection(draft);
      if (res.ok) {
        const srvName = res.server_info?.name || "next-egg-mcp";
        const nextDraft = {
          ...draft,
          targetUrl: res.app_url || draft.targetUrl,
        };
        setDraft(nextDraft);
        setStatusMsg(`সংযুক্ত — ${srvName} (${res.tools_count || 0} টি টুল)`);
        onSave(nextDraft, true);
      } else {
        setStatusMsg(`সংযোগ ব্যর্থ: ${res.error || "Unknown error"}`);
        onSave(draft, false);
      }
    } catch (err) {
      setStatusMsg(`নেটওয়ার্ক এরর: ${err instanceof Error ? err.message : String(err)}`);
      onSave(draft, false);
    } finally {
      setTesting(false);
    }
  };

  return (
    <>
      <div className="mono-modal-backdrop" onClick={onClose} />
      <section className="mono-modal" role="dialog" aria-modal="true" aria-label="MCP settings">
        <div className="mono-modal-head">
          <h2 className="mono-modal-title">Next Egg AI · MCP সেটিংস</h2>
          <button
            type="button"
            className="icon-btn is-muted"
            aria-label="Close settings"
            onClick={onClose}
          >
            <svg
              width="18"
              height="18"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.9"
              strokeLinecap="round"
              aria-hidden="true"
            >
              <path d="M18 6 6 18M6 6l12 12" />
            </svg>
          </button>
        </div>

        <div className="mono-modal-body">
          <div className="mono-field">
            <label htmlFor="mcp-json-input">
              mcpServers JSON বা Compact SLM কোড পেস্ট করুন (ঐচ্ছিক — অটো URL ও কী নেবে)
            </label>
            <textarea
              id="mcp-json-input"
              value={draft.mcpConfigJson}
              placeholder='{"mcpServers":{"next_egg":{"serverUrl":"https://...","headers":{"Authorization":"Bearer egg_mcp_..."}}}} বা Compact SLM কোড'
              onChange={(e) => handleMcpJsonChange(e.target.value)}
            />
          </div>

          <div className="mono-field">
            <label htmlFor="target-url-input">Target Server URL</label>
            <input
              id="target-url-input"
              type="url"
              value={draft.targetUrl}
              placeholder="https://shahariar6566-qwen-chat.hf.space"
              onChange={(e) => setDraft({ ...draft, targetUrl: e.target.value })}
            />
          </div>

          <div className="mono-field">
            <label htmlFor="mcp-key-input">
              MCP API Key (সার্ভারে ডিফল্ট কী থাকলে খালি রাখুন)
            </label>
            <input
              id="mcp-key-input"
              type="password"
              value={draft.mcpApiKey}
              placeholder="egg_mcp_..."
              onChange={(e) => setDraft({ ...draft, mcpApiKey: e.target.value })}
            />
          </div>

          <div className="mono-field">
            <label>প্রসেস অনুমতি মোড (Agent Permission Mode)</label>
            <div className="perm-mode-switch" role="group" aria-label="Permission mode">
              <button
                type="button"
                className={`perm-mode-option ${draft.permissionMode === "normal" ? "is-active" : ""}`}
                onClick={() => setDraft({ ...draft, permissionMode: "normal" })}
              >
                <span className="perm-mode-title">Normal Mode</span>
                <span className="perm-mode-sub">ডাটা সেভ বা পরিবর্তনের আগে পারমিশন চাইবে</span>
              </button>
              <button
                type="button"
                className={`perm-mode-option ${draft.permissionMode === "turbo" ? "is-active" : ""}`}
                onClick={() => setDraft({ ...draft, permissionMode: "turbo" })}
              >
                <span className="perm-mode-title">Turbo Mode</span>
                <span className="perm-mode-sub">কোনো পারমিশন ছাড়াই সব প্রসেস অটো চলবে</span>
              </button>
            </div>
          </div>

          <div className="mono-field">
            <label htmlFor="max-tokens-range">
              Max Tokens: <strong>{draft.maxNewTokens}</strong>
            </label>
            <input
              id="max-tokens-range"
              type="range"
              min={256}
              max={2048}
              step={128}
              value={draft.maxNewTokens}
              onChange={(e) => setDraft({ ...draft, maxNewTokens: Number(e.target.value) })}
            />
          </div>

          <div className="mono-status-box">
            {statusMsg ? (
              <div>{statusMsg}</div>
            ) : health ? (
              <div>
                {isCustomTarget ? (
                  <>
                    <strong>টার্গেট সার্ভার:</strong> {cleanAppUrl}
                    <br />
                    <strong>টার্গেট MCP:</strong>{" "}
                    {isCustomVerified
                      ? "সংযুক্ত (যাচাইকৃত)"
                      : draft.mcpApiKey.trim()
                        ? "যাচাই করা হয়নি — 'সংযোগ যাচাই ও সেভ করুন' চাপুন"
                        : "MCP API Key দিন অথবা 'সংযোগ যাচাই ও সেভ করুন' চাপুন"}
                    <br />
                  </>
                ) : (
                  <>
                    <strong>MCP (ডিফল্ট স্পেস):</strong>{" "}
                    {health.mcp_connected ? "সংযুক্ত" : "সংযোগ বিচ্ছিন্ন"}
                    <br />
                  </>
                )}
                <strong>মডেল:</strong> {health.lora_version || health.model}
                <br />
                <strong>ডিভাইস:</strong> {health.device}
                <br />
                <strong>ট্রেইনার:</strong> মাহফুজ আহমেদ (Mahfuz Ahmed)
              </div>
            ) : (
              <div>ব্যাকএন্ড স্ট্যাটাস যাচাই হচ্ছে...</div>
            )}
          </div>
        </div>

        <div className="mono-modal-foot">
          <button
            type="button"
            className="mono-primary-btn"
            disabled={testing}
            onClick={handleSaveAndTest}
          >
            {testing ? "যাচাই হচ্ছে..." : "সংযোগ যাচাই ও সেভ করুন"}
          </button>
          <button
            type="button"
            className="mono-secondary-link"
            disabled={testing}
            onClick={handleSaveOnly}
          >
            সেভ করুন
          </button>
          {showAppLink && (
            <a
              className="mono-secondary-link"
              href={cleanAppUrl}
              target="_blank"
              rel="noopener noreferrer"
            >
              অ্যাপ খুলুন
            </a>
          )}
        </div>
      </section>
    </>
  );
}
