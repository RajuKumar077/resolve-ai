import type { AssistResponse, DraftStatus } from "../api";
import { Bot, FileText, Info } from "lucide-react";

const STATUS_COPY: Record<DraftStatus, string> = {
  drafted: "Draft ready for review",
  out_of_scope: "No draft: the message is outside the supported intents.",
  llm_disabled: "Drafting is off. Set RESOLVEAI_LLM_PROVIDER to enable it.",
  no_relevant_sources: "No draft: no approved answer was similar enough to this message.",
  insufficient_context: "No draft: the approved answers don't cover this question.",
  uncited_draft: "Draft has no citations. Check it carefully before using it.",
  llm_error: "No draft: the language model is unavailable right now.",
  skipped: "No draft was produced.",
};

export function DraftPanel({ result }: { result: AssistResponse }) {
  const hasDraft = Boolean(result.draft);

  return (
    <div className="draft-panel">
      <div className="draft-heading">
        <span className="panel-icon"><Bot size={15} /></span>
        <div>
          <strong>Suggested reply</strong>
          <span>{STATUS_COPY[result.draft_status]}{result.llm_model ? ` · ${result.llm_model}` : ""}</span>
        </div>
      </div>

      {hasDraft ? (
        <p className="draft-text">{result.draft}</p>
      ) : (
        <div className="draft-empty"><Info size={13} /><span>{STATUS_COPY[result.draft_status]}</span></div>
      )}

      {result.citations.length > 0 && (
        <div className="draft-sources">
          <span className="result-label">SOURCES</span>
          {result.citations.map((citation) => (
            <details key={citation.number} className="source-item">
              <summary><FileText size={12} /> [{citation.number}] {citation.instruction}<em>{(citation.score * 100).toFixed(0)}% match</em></summary>
              <p>{citation.response}</p>
            </details>
          ))}
        </div>
      )}
    </div>
  );
}

export function StreamingDraftPanel({ draft }: { draft: string }) {
  return (
    <div className="draft-panel" aria-live="polite">
      <div className="draft-heading">
        <span className="panel-icon"><Bot size={15} /></span>
        <div>
          <strong>Suggested reply</strong>
          <span>Draft in progress · review citations when complete</span>
        </div>
      </div>
      <p className="draft-text">{draft}<span className="streaming-cursor" aria-hidden="true" /></p>
    </div>
  );
}
