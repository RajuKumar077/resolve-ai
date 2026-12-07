import { useState, type FormEvent } from "react";
import {
  Activity,
  ArrowUpRight,
  Bot,
  Check,
  ChevronDown,
  CircleHelp,
  Clock3,
  LoaderCircle,
  MessageSquareText,
  Send,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Zap,
} from "lucide-react";

type IntentPrediction = { intent: string; probability: number };
type PredictionResponse = {
  message: string;
  predicted_intent: string;
  probability: number;
  decision: "accepted" | "needs_review";
  requires_review: boolean;
  threshold: number;
  top_predictions: IntentPrediction[];
};
type ActivityItem = PredictionResponse & { id: number; createdAt: Date };

const EXAMPLES = [
  "I want to cancel my purchase",
  "Where is my order?",
  "Please send me my invoice",
];

function formatIntent(intent: string) {
  return intent.replaceAll("_", " ");
}

function App() {
  const [message, setMessage] = useState("");
  const [result, setResult] = useState<PredictionResponse | null>(null);
  const [activity, setActivity] = useState<ActivityItem[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState("");

  async function analyzeMessage(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const trimmedMessage = message.trim();
    if (!trimmedMessage || isLoading) return;

    setIsLoading(true);
    setError("");
    setResult(null);

    try {
      const response = await fetch(
        `${import.meta.env.VITE_API_BASE_URL ?? ""}/api/v1/predict`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ message: trimmedMessage }),
        },
      );

      if (!response.ok) {
        const body = await response.json().catch(() => null);
        throw new Error(
          body?.detail ?? `The prediction request failed (${response.status}).`,
        );
      }

      const prediction = (await response.json()) as PredictionResponse;
      setResult(prediction);
      setActivity((current) => [
        { ...prediction, id: Date.now(), createdAt: new Date() },
        ...current,
      ].slice(0, 5));
    } catch (requestError) {
      setError(
        requestError instanceof TypeError
          ? "Can't reach the ResolveAI API. Check that the backend is running and the API URL is configured."
          : requestError instanceof Error
            ? requestError.message
            : "Something went wrong while analyzing this message.",
      );
    } finally {
      setIsLoading(false);
    }
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a className="brand" href="#home" aria-label="ResolveAI home">
          <span className="brand-mark"><Sparkles size={18} strokeWidth={2.4} /></span>
          <span>resolve<span className="brand-ai">ai</span></span>
        </a>

        <div className="workspace-switcher">
          <div className="workspace-avatar">N</div>
          <div className="workspace-copy"><strong>Northstar Support</strong><span>Workspace</span></div>
          <ChevronDown size={15} className="muted-icon" />
        </div>

        <nav className="primary-nav" aria-label="Main navigation">
          <a className="nav-item active" href="#home"><Activity size={17} /><span>Overview</span></a>
          <a className="nav-item" href="#analyzer"><MessageSquareText size={17} /><span>Message analyzer</span></a>
          <a className="nav-item" href="#activity"><Activity size={17} /><span>Activity</span></a>
          <a className="nav-item" href="#review"><ShieldAlert size={17} /><span>Review routing</span></a>
        </nav>

        <div className="sidebar-bottom">
          <div className="model-status"><span className="status-dot" /><div><strong>Intent model</strong><span>Connected · v1.0</span></div><span className="status-pulse" /></div>
          <a className="nav-item help-link" href="#help"><CircleHelp size={17} /><span>Help center</span><ArrowUpRight size={14} /></a>
          <button className="profile-button" type="button">
            <span className="profile-avatar">RK</span>
            <span className="profile-copy"><strong>Raj Kumar</strong><span>Administrator</span></span>
            <ChevronDown size={15} className="muted-icon" />
          </button>
        </div>
      </aside>

      <main className="main-area" id="home">
        <header className="topbar">
          <div className="breadcrumbs"><span>Workspace</span><span className="crumb-slash">/</span><strong>Overview</strong></div>
          <div className="topbar-actions">
            <div className="system-pill"><span className="status-dot" /> Prediction API</div>
            <button className="top-avatar" type="button" aria-label="Your profile">RK</button>
          </div>
        </header>

        <div className="page-content">
          <section className="welcome-row">
            <div>
              <div className="eyebrow"><span className="eyebrow-line" /> RESOLVEAI · SUPPORT INTELLIGENCE</div>
              <h1>Clarity for every conversation.</h1>
              <p className="page-subtitle">Understand what customers need. Keep your team in control.</p>
            </div>
            <button className="date-button" type="button"><Clock3 size={15} /> Today <ChevronDown size={14} /></button>
          </section>

          <section className="stats-grid" aria-label="Model overview">
            <article className="stat-card">
              <div className="stat-top"><span className="stat-icon lavender"><Bot size={17} /></span><span className="stat-caption">INTENT MODEL</span></div>
              <div className="stat-value model-version">Hybrid intent model</div><div className="stat-label">Character TF-IDF + sentence embeddings</div>
            </article>
            <article className="stat-card">
              <div className="stat-top"><span className="stat-icon green"><ShieldCheck size={17} /></span><span className="stat-caption">CONFIDENCE POLICY</span></div>
              <div className="stat-value">70<span className="stat-unit">%</span></div><div className="stat-label">Confidence threshold for auto-accept</div>
            </article>
            <article className="stat-card">
              <div className="stat-top"><span className="stat-icon amber"><ShieldAlert size={17} /></span><span className="stat-caption">HUMAN OVERSIGHT</span></div>
              <div className="stat-value">Human<span className="stat-unit"> review</span></div><div className="stat-label">Low confidence predictions are flagged</div>
            </article>
            <article className="stat-card model-card">
              <div className="stat-top"><span className="stat-icon blue"><Zap size={17} /></span><span className="stat-caption">MODEL EVALUATION</span></div>
              <div className="stat-value">99.8<span className="stat-unit">%</span></div><div className="stat-label">Validation accuracy · offline report</div>
            </article>
          </section>

          <section className="work-grid">
            <article className="panel analyzer-panel" id="analyzer">
              <div className="panel-heading">
                <div className="panel-title-wrap"><span className="panel-icon"><Sparkles size={16} /></span><div><h2>Analyze a message</h2><p>Explore intent, confidence, and the recommended next step.</p></div></div>
                <span className="beta-tag">MODEL PREVIEW</span>
              </div>

              <form onSubmit={analyzeMessage}>
                <label className="input-label" htmlFor="customer-message">MESSAGE</label>
                <div className="textarea-wrap">
                  <textarea
                    id="customer-message"
                    value={message}
                    onChange={(event) => setMessage(event.target.value.slice(0, 5000))}
                    placeholder="For example, “I still haven’t received my order. Can you help?”"
                    maxLength={5000}
                    rows={5}
                  />
                  <div className="textarea-footer"><span><span className="privacy-dot" /> Message is processed securely</span><span>{message.length} / 5,000</span></div>
                </div>
                <div className="example-row"><span>Try an example</span>{EXAMPLES.map((example) => <button className="example-chip" key={example} type="button" onClick={() => setMessage(example)}>{example}</button>)}</div>
                {error && <div className="error-message" role="alert">{error}</div>}
                <div className="analyze-footer"><span className="engine-note"><span className="status-dot" /> Model ready to analyze</span><button className="analyze-button" type="submit" disabled={!message.trim() || isLoading}>{isLoading ? <><LoaderCircle className="spin" size={15} /> Analyzing...</> : <><Sparkles size={15} /> Analyze message <Send size={13} /></>}</button></div>
              </form>

              {result && <div className="result-card" aria-live="polite">
                <div className="result-heading"><div className="result-title"><span className="result-check"><Check size={15} /></span><div><strong>Analysis complete</strong><span>Intent prediction from the current model</span></div></div><span className={`decision-badge ${result.requires_review ? "needs-review" : "accepted"}`}>{result.requires_review ? <ShieldAlert size={13} /> : <ShieldCheck size={13} />}{result.requires_review ? "Needs review" : "Auto-accepted"}</span></div>
                <div className="result-primary"><div><span className="result-label">PREDICTED INTENT</span><div className="intent-name">{formatIntent(result.predicted_intent)}</div></div><div className="confidence-block"><span className="result-label">CONFIDENCE</span><strong>{(result.probability * 100).toFixed(1)}<small>%</small></strong></div></div>
                <div className="confidence-track"><span style={{ width: `${Math.min(result.probability * 100, 100)}%` }} /><i style={{ left: `${result.threshold * 100}%` }} /></div><div className="threshold-caption"><span>0%</span><span>Review threshold · {(result.threshold * 100).toFixed(0)}%</span><span>100%</span></div>
                {result.top_predictions.length > 1 && <div className="alternatives"><span className="result-label">OTHER POSSIBLE INTENTS</span>{result.top_predictions.slice(1).map((prediction) => <div className="alternative-row" key={prediction.intent}><span>{formatIntent(prediction.intent)}</span><div className="mini-track"><i style={{ width: `${Math.min(prediction.probability * 100, 100)}%` }} /></div><strong>{(prediction.probability * 100).toFixed(1)}%</strong></div>)}</div>}
              </div>}
            </article>

            <div className="right-column">
              <article className="panel activity-panel" id="activity">
                <div className="panel-heading compact-heading"><div><h2>Recent activity</h2><p>Your latest message analyses.</p></div><button className="text-button" type="button">View all <ArrowUpRight size={13} /></button></div>
                {activity.length === 0 ? <div className="empty-activity"><span className="empty-icon"><MessageSquareText size={18} /></span><strong>No analyses yet</strong><span>Run your first message analysis to see it here.</span></div> : <div className="activity-list">{activity.map((item) => <div className="activity-item" key={item.id}><span className={`activity-icon ${item.requires_review ? "activity-review" : "activity-accepted"}`}>{item.requires_review ? <ShieldAlert size={15} /> : <Check size={15} />}</span><div className="activity-copy"><strong>{formatIntent(item.predicted_intent)}</strong><span>{item.message}</span></div><div className="activity-meta"><strong>{(item.probability * 100).toFixed(0)}%</strong><span>{item.createdAt.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</span></div></div>)}</div>}
                <div className="activity-footer"><span>Only this browser session is shown</span><ArrowUpRight size={13} /></div>
              </article>

              <article className="insight-card">
                <div className="insight-orb"><Sparkles size={16} /></div><span className="insight-kicker">RESOLVEAI INSIGHT</span><h3>Humans stay in the loop.</h3><p>Messages below the confidence threshold are flagged for a support agent to review before action is taken.</p><a href="#analyzer">How routing works <ArrowUpRight size={13} /></a><span className="insight-decoration decoration-one" /><span className="insight-decoration decoration-two" />
              </article>

              <div className="privacy-note"><ShieldCheck size={14} /><span>Predictions assist your team. Always review before taking action.</span></div>
            </div>
          </section>

          <footer className="page-footer"><span>© 2026 ResolveAI <span className="footer-separator">·</span> Support intelligence, with people in control.</span><span>Prototype dashboard · session activity only</span></footer>
        </div>
      </main>
    </div>
  );
}

export default App;
