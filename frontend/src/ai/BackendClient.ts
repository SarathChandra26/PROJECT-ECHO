import type {
  MetricsPayload,
  MovementClassIndex,
  MovementSample,
  PredictionResult,
  TrainingStatusResponse,
} from "../utils/types";

const DEFAULT_API_BASE =
  (import.meta as unknown as { env?: { VITE_API_URL?: string } }).env?.VITE_API_URL ||
  (typeof window !== "undefined" && window.location.port === "8000"
    ? window.location.origin
    : "http://127.0.0.1:8000");

export class BackendClient {
  public connected = false;
  public modelLoaded = false;
  public modelVersion = 0;

  private lastPredictionId: number | null = null;

  constructor(private baseUrl = DEFAULT_API_BASE) {}

  private async request<T>(path: string, options: RequestInit = {}, timeoutMs = 3000): Promise<T | null> {
    const ctrl = new AbortController();
    const timer = window.setTimeout(() => ctrl.abort(), timeoutMs);
    try {
      const resp = await fetch(`${this.baseUrl}${path}`, {
        ...options,
        headers: {
          "Content-Type": "application/json",
          ...(options.headers ?? {}),
        },
        signal: ctrl.signal,
      });
      if (!resp.ok) {
        return null;
      }
      this.connected = true;
      return (await resp.json()) as T;
    } catch {
      this.connected = false;
      return null;
    } finally {
      window.clearTimeout(timer);
    }
  }

  public async checkHealth(): Promise<{
    connected: boolean;
    modelLoaded: boolean;
    modelVersion: number;
  }> {
    const res = await this.request<{
      status: string;
      model_loaded: boolean;
      model_version: number;
    }>("/health", { method: "GET" }, 2000);
    if (!res) {
      this.connected = false;
      return { connected: false, modelLoaded: this.modelLoaded, modelVersion: this.modelVersion };
    }
    this.connected = true;
    this.modelLoaded = res.model_loaded;
    this.modelVersion = res.model_version;
    return {
      connected: true,
      modelLoaded: this.modelLoaded,
      modelVersion: this.modelVersion,
    };
  }

  public async startSession(
    sessionId: string,
    roundNumber: number
  ): Promise<{
    round_id?: number;
    model_loaded: boolean;
    model_version: number;
    drone_assignments?: import("../utils/types").DroneAssignment[];
    previous_path?: import("../utils/types").PathPoint[];
  } | null> {
    this.lastPredictionId = null;
    const res = await this.request<{
      round_id: number;
      model_loaded: boolean;
      model_version: number;
      drone_assignments?: import("../utils/types").DroneAssignment[];
      previous_path?: import("../utils/types").PathPoint[];
    }>("/session/start", {
      method: "POST",
      body: JSON.stringify({ session_id: sessionId, round_number: roundNumber }),
    });
    if (res) {
      this.modelLoaded = res.model_loaded;
      this.modelVersion = res.model_version;
    }
    return res;
  }

  public async endSession(params: {
    sessionId: string;
    roundId?: number;
    outcome: string;
    survivalTimeSec: number;
    enemiesDefeated: number;
  }): Promise<void> {
    await this.request("/session/end", {
      method: "POST",
      body: JSON.stringify({
        session_id: params.sessionId,
        round_id: params.roundId,
        outcome: params.outcome,
        survival_time_sec: params.survivalTimeSec,
        enemies_defeated: params.enemiesDefeated,
      }),
    });
  }

  public async uploadGameplayBatch(records: MovementSample[]): Promise<boolean> {
    if (records.length === 0) return true;
    const res = await this.request<{ inserted: number }>("/gameplay/record", {
      method: "POST",
      body: JSON.stringify({ records }),
    });
    return res !== null;
  }

  public async requestPrediction(params: {
    sessionId: string;
    roundNumber: number;
    timestampMs: number;
    records: MovementSample[];
    actualCurrentClass: MovementClassIndex;
  }): Promise<PredictionResult | null> {
    if (params.records.length < 5) return null;
    const payload = {
      session_id: params.sessionId,
      round_number: params.roundNumber,
      timestamp_ms: params.timestampMs,
      records: params.records,
      last_prediction_id: this.lastPredictionId,
      actual_class: this.lastPredictionId !== null ? params.actualCurrentClass : null,
    };
    const res = await this.request<PredictionResult>(
      "/prediction",
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
      1800
    );
    if (res) {
      this.modelLoaded = res.model_loaded;
      this.modelVersion = res.model_version;
      this.lastPredictionId = res.prediction_id;
    }
    return res;
  }

  public async startTraining(params: {
    sessionId?: string;
    roundNumber: number;
    epochs?: number;
    continueTraining?: boolean;
    scope?: "all" | "session";
  }): Promise<TrainingStatusResponse | null> {
    return this.request<TrainingStatusResponse>(
      "/training/start",
      {
        method: "POST",
        body: JSON.stringify({
          session_id: params.sessionId ?? null,
          round_number: params.roundNumber,
          epochs: params.epochs ?? 35,
          continue_training: params.continueTraining ?? false,
          scope: params.scope ?? "all",
        }),
      },
      15000
    );
  }

  public async getTrainingStatus(): Promise<TrainingStatusResponse | null> {
    const res = await this.request<TrainingStatusResponse>("/training/status", { method: "GET" }, 3000);
    if (res && res.status === "completed" && res.latest_result) {
      this.modelLoaded = true;
      this.modelVersion = res.latest_result.model_version;
    }
    return res;
  }

  public async getMetrics(sessionId?: string): Promise<MetricsPayload | null> {
    const qs = sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : "";
    const res = await this.request<MetricsPayload>(`/metrics${qs}`, { method: "GET" }, 4000);
    if (res) {
      this.modelLoaded = res.model_status.model_loaded;
      this.modelVersion = res.model_status.model_version;
    }
    return res;
  }

  public async resetAIMemory(): Promise<boolean> {
    const res = await this.request<{ status: string }>("/model/reset", { method: "POST" }, 5000);
    if (res) {
      this.modelLoaded = false;
      this.modelVersion = 0;
      this.lastPredictionId = null;
      return true;
    }
    return false;
  }
}
