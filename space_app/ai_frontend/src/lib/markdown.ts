const CURSOR_SENTINEL = "\uE000";

const ICON_CLIPBOARD_SVG = `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect width="14" height="14" x="8" y="8" rx="2" ry="2"></rect><path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2"></path></svg>`;

export function escapeHtml(str: string): string {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function formatInlineMarkdown(escaped: string): string {
  let html = escaped.replace(/`([^`\n]+)`/g, '<code class="inline-code">$1</code>');
  html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  return html;
}

export function renderMarkdown(rawText: string, withStreamingCursor = false): string {
  if (!rawText && !withStreamingCursor) return "";

  const source = withStreamingCursor ? rawText + CURSOR_SENTINEL : rawText;

  const tokens: Array<{ type: "text" | "code"; value: string; lang?: string }> = [];
  const fenceRegex = /```([a-zA-Z0-9_+-]*)\n([\s\S]*?)(?:```|$)/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;

  while ((match = fenceRegex.exec(source)) !== null) {
    if (match.index > lastIndex) {
      tokens.push({ type: "text", value: source.slice(lastIndex, match.index) });
    }
    tokens.push({
      type: "code",
      lang: match[1] || "code",
      value: match[2].replace(/\n$/, ""),
    });
    lastIndex = fenceRegex.lastIndex;
  }
  if (lastIndex < source.length) {
    tokens.push({ type: "text", value: source.slice(lastIndex) });
  }

  const htmlParts: string[] = [];

  for (const tok of tokens) {
    if (tok.type === "code") {
      const lang = escapeHtml(tok.lang || "code");
      const cleanCodeForCopy = tok.value.split(CURSOR_SENTINEL).join("");
      const encoded = encodeURIComponent(cleanCodeForCopy);
      const renderedCode = escapeHtml(tok.value)
        .split(CURSOR_SENTINEL)
        .join('<span class="stream-cursor" aria-hidden="true"></span>');

      htmlParts.push(`
        <div class="code-block-wrap">
          <div class="code-block-header">
            <span>${lang}</span>
            <button
              type="button"
              data-copy-code="${encoded}"
              aria-label="Copy code"
              title="Copy"
              class="icon-btn is-muted code-copy-icon-btn"
            >${ICON_CLIPBOARD_SVG}</button>
          </div>
          <pre class="code-block-pre"><code>${renderedCode}</code></pre>
        </div>
      `);
      continue;
    }

    const blocks = tok.value.trim().split(/\n{2,}/);
    for (const block of blocks) {
      const trimmed = block.trim();
      if (!trimmed) continue;

      const lines = trimmed.split("\n");
      if (lines.length === 1 && /^#{1,3}\s+/.test(trimmed)) {
        const levelMatch = trimmed.match(/^(#{1,3})/);
        const level = levelMatch ? levelMatch[1].length : 2;
        const tag = level <= 2 ? "h2" : "h3";
        const content = formatInlineMarkdown(escapeHtml(trimmed.replace(/^#{1,3}\s+/, "")));
        htmlParts.push(`<${tag}>${content}</${tag}>`);
        continue;
      }

      const isBullet = lines.every((l) => /^[-*•]\s+/.test(l.trim()));
      const isOrdered = lines.every((l) => /^\d+\.\s+/.test(l.trim()));

      if (isBullet) {
        const items = lines
          .map((l) => `<li>${formatInlineMarkdown(escapeHtml(l.trim().replace(/^[-*•]\s+/, "")))}</li>`)
          .join("");
        htmlParts.push(`<ul>${items}</ul>`);
      } else if (isOrdered) {
        const items = lines
          .map((l) => `<li>${formatInlineMarkdown(escapeHtml(l.trim().replace(/^\d+\.\s+/, "")))}</li>`)
          .join("");
        htmlParts.push(`<ol>${items}</ol>`);
      } else {
        const para = lines
          .map((l) => formatInlineMarkdown(escapeHtml(l)))
          .join("<br />");
        htmlParts.push(`<p>${para}</p>`);
      }
    }
  }

  return htmlParts
    .join("")
    .split(CURSOR_SENTINEL)
    .join('<span class="stream-cursor" aria-hidden="true"></span>');
}

export function copyTextSafe(text: string): boolean {
  try {
    if (typeof navigator !== "undefined" && navigator.clipboard && window.isSecureContext) {
      navigator.clipboard.writeText(text).catch(() => {});
      return true;
    }
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.top = "-9999px";
    ta.style.left = "-9999px";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.focus();
    ta.select();
    ta.setSelectionRange(0, text.length);
    const ok = document.execCommand("copy");
    document.body.removeChild(ta);
    return ok;
  } catch {
    return false;
  }
}
