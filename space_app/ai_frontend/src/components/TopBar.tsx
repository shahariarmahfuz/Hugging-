"use client";

interface TopBarProps {
  theme: "dark" | "light";
  drawerOpen: boolean;
  onOpenDrawer: () => void;
  onNewChat: () => void;
  onToggleTheme: () => void;
}

export default function TopBar({
  theme,
  drawerOpen,
  onOpenDrawer,
  onNewChat,
  onToggleTheme,
}: TopBarProps) {
  const isLight = theme === "light";

  return (
    <header className="mono-topbar">
      <div className="mono-topbar-inner">
        <div className="topbar-left">
          <button
            type="button"
            aria-label="Open menu"
            title="Menu"
            aria-controls="menuDrawer"
            aria-expanded={drawerOpen}
            className="icon-btn"
            onClick={onOpenDrawer}
          >
            <svg
              width="20"
              height="20"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.85"
              strokeLinecap="round"
              aria-hidden="true"
            >
              <line x1="4" y1="8.5" x2="20" y2="8.5" />
              <line x1="4" y1="15.5" x2="14.5" y2="15.5" />
            </svg>
          </button>

          <span className="brand-wordmark">Next Egg AI</span>
        </div>

        <div className="topbar-right">
          <button
            type="button"
            aria-label="New chat"
            title="New chat"
            className="icon-btn"
            onClick={onNewChat}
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
              <path d="M12 3H5a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7" />
              <path d="M18.375 2.625a1 1 0 0 1 3 3l-9.013 9.014a2 2 0 0 1-.853.505l-2.873.84a.5.5 0 0 1-.62-.62l.84-2.873a2 2 0 0 1 .506-.852z" />
            </svg>
          </button>

          <button
            type="button"
            aria-label={isLight ? "Switch to dark mode" : "Switch to light mode"}
            title="Toggle theme"
            className="icon-btn"
            onClick={onToggleTheme}
          >
            {isLight ? (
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
                <path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z" />
              </svg>
            ) : (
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
                <circle cx="12" cy="12" r="4" />
                <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41" />
              </svg>
            )}
          </button>
        </div>
      </div>
    </header>
  );
}
