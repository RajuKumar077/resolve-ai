import { useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, formatIntent, percent, type Insights } from "../api";

const RANGES = [7, 30, 90];

export function InsightsPage() {
  const [days, setDays] = useState(7);
  const [data, setData] = useState<Insights | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    api.insights(days)
      .then((result) => { if (active) { setData(result); setError(""); } })
      .catch((e: Error) => { if (active) setError(e.message); });
    return () => { active = false; };
  }, [days]);

  return (
    <div className="page-content">
      <section className="welcome-row">
        <div>
          <div className="eyebrow"><span className="eyebrow-line" /> OPERATIONS</div>
          <h1>Insights</h1>
          <p className="page-subtitle">Volume, automation and agent agreement over time.</p>
        </div>
        <div className="range-switch">
          {RANGES.map((range) => (
            <button key={range} type="button" className={range === days ? "active" : ""} onClick={() => setDays(range)}>{range}d</button>
          ))}
        </div>
      </section>

      {error && <div className="error-message" role="alert">{error}</div>}
      {data && (
        <>
          <section className="stats-grid">
            <Stat caption="PREDICTIONS" value={String(data.total_predictions)} label={`Last ${data.days} days`} />
            <Stat caption="AUTOMATION RATE" value={`${percent(data.automation_rate)}%`} label="Accepted without review" />
            <Stat caption="REVIEWED" value={String(data.reviewed)} label="Agent decisions recorded" />
            <Stat caption="AGENT AGREEMENT" value={`${percent(data.reviewed_accuracy)}%`} label="Reviewed intents the model got right" />
          </section>

          <section className="insights-grid">
            <article className="panel chart-panel">
              <h2>Daily volume</h2>
              <ResponsiveContainer width="100%" height={220}>
                <LineChart data={data.daily_volume}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#eceef3" />
                  <XAxis dataKey="date" fontSize={10} />
                  <YAxis allowDecimals={false} fontSize={10} />
                  <Tooltip />
                  <Line type="monotone" dataKey="count" stroke="#6e64d9" strokeWidth={2} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </article>

            <article className="panel chart-panel">
              <h2>Top intents</h2>
              <ResponsiveContainer width="100%" height={220}>
                <BarChart data={data.top_intents.map((row) => ({ ...row, intent: formatIntent(row.intent) }))} layout="vertical" margin={{ left: 40 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#eceef3" />
                  <XAxis type="number" allowDecimals={false} fontSize={10} />
                  <YAxis type="category" dataKey="intent" width={120} fontSize={10} />
                  <Tooltip />
                  <Bar dataKey="count" fill="#9a8ff0" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </article>
          </section>
        </>
      )}
    </div>
  );
}

function Stat({ caption, value, label }: { caption: string; value: string; label: string }) {
  return (
    <article className="stat-card">
      <div className="stat-top"><span className="stat-caption">{caption}</span></div>
      <div className="stat-value">{value}</div>
      <div className="stat-label">{label}</div>
    </article>
  );
}
