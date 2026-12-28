// Typed client for the ResolveAI API. Sends X-API-Key when VITE_API_KEY is set.

export type Decision = "accepted" | "needs_review" | "out_of_scope";
export type IntentPrediction = { intent: string; probability: number };

export type PredictionResponse = {
  message: string;
  predicted_intent: string;
  probability: number;
  decision: Decision;
  requires_review: boolean;
  threshold: number;
  similarity: number | null;
  ood_score: number | null;
  ood_threshold: number | null;
  top_predictions: IntentPrediction[];
};

export type ModelInfo = {
  model_name: string;
  trained_at: string | null;
  acceptance_threshold: number;
  ood_threshold: number | null;
  metrics: Record<string, number>;
};

export type ModelVersionSummary = {
  version: string;
  stage: "candidate" | "production" | "archived";
  metrics: Record<string, number>;
  created_at: string;
  active: boolean;
};

export type ModelRegistry = {
  active_version: string;
  active_stage: "production" | "loaded";
  model_name: string;
  versions: ModelVersionSummary[];
};

export type Source = { id: number; intent: string; instruction: string; response: string; score: number };
export type Citation = Source & { number: number };

export type DraftStatus =
  | "drafted" | "out_of_scope" | "llm_disabled" | "no_relevant_sources"
  | "insufficient_context" | "uncited_draft" | "llm_error" | "skipped";

export type AssistResponse = {
  ticket_id: number | null;
  prediction_id: number | null;
  prediction: PredictionResponse;
  draft: string | null;
  draft_status: DraftStatus;
  citations: Citation[];
  invalid_citations: number[];
  sources: Source[];
  llm_model: string | null;
};

export type ReviewItem = {
  prediction_id: number;
  ticket_id: number;
  message: string;
  predicted_intent: string;
  probability: number;
  similarity: number | null;
  margin: number;
  decision: Decision;
  top_predictions: IntentPrediction[];
  draft_reply: string | null;
  created_at: string;
};

export type DraftAction = "approved" | "edited" | "rejected";

export type Insights = {
  days: number;
  total_predictions: number;
  decisions: Record<string, number>;
  automation_rate: number | null;
  top_intents: { intent: string; count: number }[];
  daily_volume: { date: string; count: number }[];
  reviewed: number;
  reviewed_accuracy: number | null;
  draft_actions: Record<string, number>;
};

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "";
const API_KEY = import.meta.env.VITE_API_KEY as string | undefined;

export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

async function assistStream(message: string, onToken: (token: string) => void): Promise<AssistResponse> {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (API_KEY && !API_KEY.startsWith("__REPLACE")) headers["X-API-Key"] = API_KEY;

  let response: Response;
  try {
    response = await fetch(`${API_BASE}/api/v1/assist/stream`, {
      method: "POST",
      headers,
      body: JSON.stringify({ message }),
    });
  } catch {
    throw new ApiError("Can't reach the ResolveAI API. Check that the backend is running and the API URL is configured.", 0);
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new ApiError(body?.detail ?? `Request failed (${response.status}).`, response.status);
  }
  if (!response.body) throw new ApiError("The ResolveAI API did not return a readable response stream.", response.status);

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let eventName = "message";
  let dataLines: string[] = [];
  let result: AssistResponse | undefined;

  const dispatch = () => {
    if (dataLines.length === 0) {
      eventName = "message";
      return;
    }

    const payload: unknown = JSON.parse(dataLines.join("\n"));
    if (eventName === "token" && typeof payload === "object" && payload !== null && "text" in payload
      && typeof payload.text === "string") {
      onToken(payload.text);
    } else if (eventName === "done") {
      result = payload as AssistResponse;
    } else if (eventName === "error") {
      const detail = typeof payload === "object" && payload !== null && "detail" in payload
        && typeof payload.detail === "string" ? payload.detail : "The streaming request failed.";
      throw new ApiError(detail, response.status);
    }
    eventName = "message";
    dataLines = [];
  };

  const parseLine = (line: string) => {
    if (line === "") {
      dispatch();
      return;
    }
    if (line.startsWith(":")) return;

    const separator = line.indexOf(":");
    const field = separator < 0 ? line : line.slice(0, separator);
    const value = separator < 0 ? "" : line.slice(separator + 1).replace(/^ /, "");
    if (field === "event") eventName = value;
    if (field === "data") dataLines.push(value);
  };

  try {
    let finished = false;
    while (!finished) {
      const chunk = await reader.read();
      buffer += decoder.decode(chunk.value, { stream: !chunk.done });
      const lines = buffer.split(/\r?\n/);
      buffer = lines.pop() ?? "";
      lines.forEach(parseLine);
      finished = chunk.done;
    }
    if (buffer) parseLine(buffer);
    dispatch();
  } finally {
    reader.releaseLock();
  }

  if (!result) throw new ApiError("The ResolveAI API stream ended before returning a final result.", response.status);
  return result;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (API_KEY && !API_KEY.startsWith("__REPLACE")) headers["X-API-Key"] = API_KEY;

  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, { ...init, headers: { ...headers, ...init?.headers } });
  } catch {
    throw new ApiError("Can't reach the ResolveAI API. Check that the backend is running and the API URL is configured.", 0);
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new ApiError(body?.detail ?? `Request failed (${response.status}).`, response.status);
  }
  return response.json() as Promise<T>;
}

export const api = {
  modelInfo: () => request<ModelInfo>("/api/v1/model"),
  modelRegistry: () => request<ModelRegistry>("/api/v1/admin/models"),
  assist: (message: string) => request<AssistResponse>("/api/v1/assist", { method: "POST", body: JSON.stringify({ message }) }),
  assistStream,
  reviewQueue: () => request<ReviewItem[]>("/api/v1/review-queue"),
  feedback: (body: { prediction_id: number; corrected_intent: string; draft_action?: DraftAction; final_reply?: string }) =>
    request("/api/v1/feedback", { method: "POST", body: JSON.stringify(body) }),
  insights: (days = 7) => request<Insights>(`/api/v1/insights?days=${days}`),
};

export function formatIntent(intent: string) {
  return intent.replaceAll("_", " ");
}

export function percent(value: number | undefined | null, digits = 0) {
  return value == null ? "—" : (value * 100).toFixed(digits);
}
