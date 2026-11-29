"use client";

interface EmptyStateProps {
  onSelectPrompt: (prompt: string) => void;
}

export default function EmptyState({ onSelectPrompt }: EmptyStateProps) {
  return (
    <section className="empty-state-shell" aria-label="Start a conversation">
      <div className="empty-hero-area">
        <h1 className="empty-headline">কোথা থেকে শুরু করব?</h1>
      </div>

      <div className="starter-list" role="group" aria-label="Starter prompts">
        <button
          type="button"
          className="starter-row-btn"
          onClick={() => onSelectPrompt("আজকে আমাদের হাতে নগদ (Cash in Hand) কত টাকা আছে?")}
        >
          <span className="starter-row-icon" aria-hidden="true">
            <svg
              width="20"
              height="20"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.6"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <polyline points="4 17 10 11 4 5" />
              <line x1="12" y1="19" x2="20" y2="19" />
            </svg>
          </span>
          <span className="starter-row-text">আজকের ক্যাশ ইন হ্যান্ড ও রিপোর্ট দেখাও</span>
        </button>

        <button
          type="button"
          className="starter-row-btn"
          onClick={() => onSelectPrompt("আজকের ডিমের স্টক রিপোর্ট দেখাও")}
        >
          <span className="starter-row-icon" aria-hidden="true">
            <svg
              width="20"
              height="20"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.6"
              strokeLinecap="round"
              strokeLinejoin="round"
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
          </span>
          <span className="starter-row-text">আজকের ডিমের স্টক রিপোর্ট দেখাও</span>
        </button>

        <button
          type="button"
          className="starter-row-btn"
          onClick={() => onSelectPrompt("কাস্টমারদের মোট বাকির সারাংশ দেখাও")}
        >
          <span className="starter-row-icon" aria-hidden="true">
            <svg
              width="20"
              height="20"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.6"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <path d="M17 3a2.85 2.83 0 1 1 4 4L7.5 20.5 2 22l1.5-5.5Z" />
              <path d="m15 5 4 4" />
            </svg>
          </span>
          <span className="starter-row-text">কাস্টমারদের মোট বাকির সারাংশ দেখাও</span>
        </button>

        <button
          type="button"
          className="starter-row-btn"
          onClick={() => onSelectPrompt("আজকে কি কোনো খরচ অ্যাড করা আছে?")}
        >
          <span className="starter-row-icon" aria-hidden="true">
            <svg
              width="20"
              height="20"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.6"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <polygon points="12 2 2 7 12 12 22 7 12 2" />
              <polyline points="2 12 12 17 22 12" />
              <polyline points="2 17 12 22 22 17" />
            </svg>
          </span>
          <span className="starter-row-text">আজকের খরচের তালিকা দেখাও</span>
        </button>
      </div>
    </section>
  );
}
