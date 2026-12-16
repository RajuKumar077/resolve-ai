import { useCallback, useEffect, useState } from "react";
import { Check, Inbox, LoaderCircle, Pencil, RefreshCw, X } from "lucide-react";
import { api, formatIntent, percent, type DraftAction, type ReviewItem } from "../api";

export function ReviewQueuePage() {
  const [items, setItems] = useState<ReviewItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [reloadKey, setReloadKey] = useState(0);

  useEffect(() => {
    let active = true;
    api.reviewQueue()
      .then((result) => { if (active) { setItems(result); setError(""); } })
      .catch((e: Error) => { if (active) setError(e.message); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [reloadKey]);

  const load = useCallback(() => {
    setLoading(true);
    setReloadKey((key) => key + 1);
  }, []);

  const resolve = (id: number) => setItems((current) => current.filter((item) => item.prediction_id !== id));

  return (
    <div className="page-content">
      <section className="welcome-row">
        <div>
          <div className="eyebrow"><span className="eyebrow-line" /> HUMAN IN THE LOOP</div>
          <h1>Review queue</h1>
          <p className="page-subtitle">Least-confident tickets first. Every correction improves the next model.</p>
        </div>
        <button className="date-button" type="button" onClick={load}><RefreshCw size={14} /> Refresh</button>
      </section>

      {error && <div className="error-message" role="alert">{error}</div>}
      {loading ? (
        <div className="panel empty-activity"><LoaderCircle className="spin" size={18} /><span>Loading…</span></div>
      ) : items.length === 0 ? (
        <div className="panel empty-activity">
          <span className="empty-icon"><Inbox size={18} /></span>
          <strong>Queue is empty</strong>
          <span>Tickets that need review will appear here.</span>
        </div>
      ) : (
        <div className="review-list">
          {items.map((item) => <ReviewCard key={item.prediction_id} item={item} onResolved={resolve} />)}
        </div>
      )}
    </div>
  );
}

function ReviewCard({ item, onResolved }: { item: ReviewItem; onResolved: (id: number) => void }) {
  const [intent, setIntent] = useState(item.predicted_intent);
  const [reply, setReply] = useState(item.draft_reply ?? "");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");
  const options = [...item.top_predictions.map((p) => p.intent), "out_of_scope"];

  async function submit(action?: DraftAction) {
    setSubmitting(true);
    setError("");
    try {
      await api.feedback({
        prediction_id: item.prediction_id,
        corrected_intent: intent,
        draft_action: item.draft_reply ? action : undefined,
        final_reply: action === "edited" ? reply : undefined,
      });
      onResolved(item.prediction_id);
    } catch (e) {
      setError((e as Error).message);
      setSubmitting(false);
    }
  }

  return (
    <article className="panel review-card">
      <div className="review-top">
        <span className={`decision-badge ${item.decision === "out_of_scope" ? "out-of-scope" : "needs-review"}`}>
          {item.decision === "out_of_scope" ? "Out of scope" : "Needs review"}
        </span>
        <span className="review-meta">#{item.ticket_id} · confidence {percent(item.probability)}% · margin {percent(item.margin)}%</span>
      </div>
      <p className="review-message">{item.message}</p>

      <label className="input-label" htmlFor={`intent-${item.prediction_id}`}>INTENT</label>
      <select id={`intent-${item.prediction_id}`} className="review-select" value={intent} onChange={(e) => setIntent(e.target.value)}>
        {options.map((option) => <option key={option} value={option}>{formatIntent(option)}</option>)}
      </select>

      {item.draft_reply && (
        <>
          <label className="input-label" htmlFor={`reply-${item.prediction_id}`}>SUGGESTED REPLY</label>
          <textarea id={`reply-${item.prediction_id}`} className="review-reply" rows={4} value={reply} onChange={(e) => setReply(e.target.value)} />
        </>
      )}

      {error && <div className="error-message" role="alert">{error}</div>}
      <div className="review-actions">
        {item.draft_reply ? (
          <>
            <button type="button" className="analyze-button" disabled={submitting} onClick={() => submit(reply === item.draft_reply ? "approved" : "edited")}>
              {reply === item.draft_reply ? <><Check size={14} /> Approve</> : <><Pencil size={14} /> Save edit</>}
            </button>
            <button type="button" className="text-button" disabled={submitting} onClick={() => submit("rejected")}><X size={13} /> Reject draft</button>
          </>
        ) : (
          <button type="button" className="analyze-button" disabled={submitting} onClick={() => submit()}><Check size={14} /> Confirm intent</button>
        )}
      </div>
    </article>
  );
}
