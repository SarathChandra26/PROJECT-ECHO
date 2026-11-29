import {
  BarController,
  BarElement,
  CategoryScale,
  Chart,
  Legend,
  LinearScale,
  LineController,
  LineElement,
  PointElement,
  Tooltip,
} from "chart.js";
import { MOVEMENT_CLASSES, type MetricsPayload } from "../utils/types";

Chart.register(
  LineController,
  LineElement,
  PointElement,
  BarController,
  BarElement,
  CategoryScale,
  LinearScale,
  Tooltip,
  Legend
);

export class DashboardModal {
  private charts: Chart[] = [];

  public destroyCharts(): void {
    for (const c of this.charts) {
      c.destroy();
    }
    this.charts = [];
  }

  public render(container: HTMLElement, metrics: MetricsPayload | null, currentRound: number, lastObserved: string, lastPredicted: string, lastConf: number): void {
    this.destroyCharts();

    if (!metrics) {
      container.innerHTML = `
        <div class="kpi-box">
          <div class="kpi-label">Backend Status</div>
          <div class="kpi-val" style="color: var(--danger);">OFFLINE / FALLBACK ACTIVE</div>
          <p class="muted" style="margin-top:6px;">Start the Python FastAPI backend (<code>uvicorn backend.main:app</code>) to inspect live PyTorch LSTM training history, SQLite metrics, and baseline comparisons.</p>
        </div>
      `;
      return;
    }

    const lt = metrics.latest_training;
    const ps = metrics.prediction_stats;
    const latestPred = ps.recent.length > 0 ? ps.recent[ps.recent.length - 1] : null;
    const lastCorrectText =
      latestPred && latestPred.is_correct !== null
        ? latestPred.is_correct === 1
          ? '<span class="badge badge-green">CORRECT</span>'
          : '<span class="badge badge-red">MISSED</span>'
        : '<span class="badge badge-amber">PENDING</span>';

    const baselineBest = lt
      ? Math.max(lt.baseline_freq_accuracy, lt.baseline_rule_accuracy)
      : 0;

    container.innerHTML = `
      <div class="kpi-grid">
        <div class="kpi-box">
          <div class="kpi-label">Current Round / Model</div>
          <div class="kpi-val">R${currentRound} · ${metrics.model_status.model_loaded ? `v${metrics.model_status.model_version}` : "UNTRAINED"}</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Recorded Samples</div>
          <div class="kpi-val">${metrics.total_records_all}</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Training Sequences</div>
          <div class="kpi-val">${lt ? lt.num_sequences : 0}</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Last Observed → Predicted</div>
          <div class="kpi-val" style="font-size:0.95rem;">${lastObserved} → ${lastPredicted} (${Math.round(lastConf * 100)}%)</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Latest Prediction Check</div>
          <div class="kpi-val" style="font-size:0.95rem;">${lastCorrectText}</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Live Accuracy</div>
          <div class="kpi-val">${ps.evaluated_predictions > 0 ? `${(ps.live_accuracy * 100).toFixed(1)}% (${ps.correct_predictions}/${ps.evaluated_predictions})` : "N/A"}</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Coin Route Accuracy</div>
          <div class="kpi-val">${lt && lt.lstm_coin_accuracy !== undefined ? `${(lt.lstm_coin_accuracy * 100).toFixed(1)}% vs ${((lt.baseline_coin_accuracy ?? 0) * 100).toFixed(1)}%` : "N/A"}</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Map Path Error (m)</div>
          <div class="kpi-val">${lt && lt.lstm_spatial_error_m !== undefined ? `${lt.lstm_spatial_error_m.toFixed(1)}m vs ${(lt.baseline_spatial_error_m ?? 0).toFixed(1)}m` : "N/A"}</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Epochs / Val Loss</div>
          <div class="kpi-val">${lt ? `${lt.epochs_trained} ep · ${lt.best_val_loss.toFixed(4)}` : "N/A"}</div>
        </div>
      </div>

      <div class="charts-grid">
        <div class="chart-card">
          <div class="chart-title">1. Training Loss vs Epochs</div>
          <div class="chart-wrap"><canvas id="chart-train-loss"></canvas></div>
        </div>
        <div class="chart-card">
          <div class="chart-title">2. Validation Loss vs Epochs</div>
          <div class="chart-wrap"><canvas id="chart-val-loss"></canvas></div>
        </div>
        <div class="chart-card">
          <div class="chart-title">3. Baseline vs LSTM Accuracy (%)</div>
          <div class="chart-wrap"><canvas id="chart-accuracy-cmp"></canvas></div>
        </div>
        <div class="chart-card">
          <div class="chart-title">4. Predicted vs Actual Movement (Recent)</div>
          <div class="chart-wrap"><canvas id="chart-pred-actual"></canvas></div>
        </div>
        <div class="chart-card">
          <div class="chart-title">5. Round-by-Round Live Accuracy</div>
          <div class="chart-wrap"><canvas id="chart-round-perf"></canvas></div>
        </div>
        <div class="chart-card">
          <div class="chart-title">6. Movement Pattern Frequency</div>
          <div class="chart-wrap"><canvas id="chart-move-freq"></canvas></div>
        </div>
      </div>

      ${this.buildComparisonAndMatrixHtml(metrics)}
    `;

    this.mountCharts(metrics);
  }

  private buildComparisonAndMatrixHtml(metrics: MetricsPayload): string {
    const lt = metrics.latest_training;
    if (!lt) {
      return `<p class="muted mono">No training runs recorded yet. Play Round 1 and train the PyTorch LSTM to unlock evaluation metrics and confusion matrix.</p>`;
    }

    const labels = MOVEMENT_CLASSES;
    const cmRows = lt.confusion_matrix
      .map(
        (row, rIdx) => `
          <tr>
            <th>${labels[rIdx] ?? rIdx}</th>
            ${row
              .map(
                (v, cIdx) =>
                  `<td style="text-align:center; background:${
                    rIdx === cIdx && v > 0
                      ? "rgba(0,229,255,0.2)"
                      : v > 0
                      ? "rgba(255,159,28,0.1)"
                      : "transparent"
                  };">${v}</td>`
              )
              .join("")}
          </tr>
        `
      )
      .join("");

    const droneRows = (lt.drone_assignments ?? metrics.model_status.drone_assignments ?? [])
      .map(
        (d) => `
          <tr>
            <td style="color:var(--accent); font-weight:700;">DRONE ${d.drone}</td>
            <td>C${d.coin_id} · ${d.coin_name}</td>
            <td>(${d.x}, ${d.z})</td>
            <td>${(d.confidence * 100).toFixed(1)}%</td>
          </tr>
        `
      )
      .join("");

    return `
      <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap:14px; margin-bottom:14px;">
        <div class="kpi-box">
          <div class="chart-title">Honest Model Comparison (Chronological Test Set)</div>
          <table class="data-table">
            <thead><tr><th>Model / Metric</th><th>Direction</th><th>Coin / Spatial</th></tr></thead>
            <tbody>
              <tr>
                <td>A. Most Frequent / Coin Persist</td>
                <td>${(lt.baseline_freq_accuracy * 100).toFixed(1)}%</td>
                <td>Coin: ${((lt.baseline_coin_accuracy ?? 0) * 100).toFixed(1)}%</td>
              </tr>
              <tr>
                <td>B. Rule-Based / Linear Velocity</td>
                <td>${(lt.baseline_rule_accuracy * 100).toFixed(1)}%</td>
                <td>Err: ${(lt.baseline_spatial_error_m ?? 0).toFixed(1)}m</td>
              </tr>
              <tr>
                <td style="color:var(--accent); font-weight:700;">C. PyTorch LSTM (v${lt.model_version})</td>
                <td style="color:var(--accent); font-weight:700;">${(lt.lstm_accuracy * 100).toFixed(1)}%</td>
                <td style="color:var(--success); font-weight:700;">Coin: ${((lt.lstm_coin_accuracy ?? 0) * 100).toFixed(1)}% · Err: ${(lt.lstm_spatial_error_m ?? 0).toFixed(1)}m</td>
              </tr>
            </tbody>
          </table>
          <div class="muted mono" style="margin-top:8px; font-size:0.75rem;">
            Round-1 Visited Coin Sequence: ${(lt.visited_coin_route ?? []).map((id) => `C${id}`).join(" → ") || "None"}
          </div>
        </div>
        <div class="kpi-box">
          <div class="chart-title">8-Drone LSTM Coin Interception Assignments (A–H)</div>
          <table class="data-table">
            <thead><tr><th>Unit</th><th>Guarded Coin / Location</th><th>Map (X, Z)</th><th>Score</th></tr></thead>
            <tbody>${droneRows || '<tr><td colspan="4" class="muted">No assignments yet</td></tr>'}</tbody>
          </table>
        </div>
      </div>
      <div class="kpi-box" style="overflow-x:auto;">
        <div class="chart-title">Confusion Matrix (Rows = Actual, Cols = Predicted)</div>
        <table class="data-table">
          <thead>
            <tr><th>Act \\ Pred</th>${labels.map((l) => `<th>${l.slice(0, 4)}</th>`).join("")}</tr>
          </thead>
          <tbody>${cmRows}</tbody>
        </table>
      </div>
    `;
  }

  private mountCharts(metrics: MetricsPayload): void {
    const lt = metrics.latest_training;
    const history = lt?.history ?? [];
    const epochs = history.map((h) => `E${h.epoch}`);

    const commonOpts = {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: "#b6c7d9", boxWidth: 12 } } },
      scales: {
        x: { ticks: { color: "#8ea4bc" }, grid: { color: "rgba(255,255,255,0.06)" } },
        y: { ticks: { color: "#8ea4bc" }, grid: { color: "rgba(255,255,255,0.06)" } },
      },
    };

    const makeLine = (id: string, label: string, data: number[], color: string) => {
      const el = document.getElementById(id) as HTMLCanvasElement | null;
      if (!el) return;
      this.charts.push(
        new Chart(el, {
          type: "line",
          data: {
            labels: epochs,
            datasets: [{ label, data, borderColor: color, backgroundColor: color, tension: 0.25, pointRadius: 2 }],
          },
          options: commonOpts,
        })
      );
    };

    makeLine("chart-train-loss", "Train Loss", history.map((h) => h.train_loss), "#00e5ff");
    makeLine("chart-val-loss", "Validation Loss", history.map((h) => h.val_loss), "#ff9f1c");

    // 3. Baseline vs LSTM Accuracy
    const accEl = document.getElementById("chart-accuracy-cmp") as HTMLCanvasElement | null;
    if (accEl) {
      this.charts.push(
        new Chart(accEl, {
          type: "bar",
          data: {
            labels: ["Most Freq", "Rule-Based", "PyTorch LSTM", "Live Round"],
            datasets: [
              {
                label: "Accuracy (%)",
                data: [
                  lt ? Number((lt.baseline_freq_accuracy * 100).toFixed(1)) : 0,
                  lt ? Number((lt.baseline_rule_accuracy * 100).toFixed(1)) : 0,
                  lt ? Number((lt.lstm_accuracy * 100).toFixed(1)) : 0,
                  Number((metrics.prediction_stats.live_accuracy * 100).toFixed(1)),
                ],
                backgroundColor: ["#64748b", "#f59e0b", "#00e5ff", "#2ee59d"],
              },
            ],
          },
          options: {
            ...commonOpts,
            scales: {
              ...commonOpts.scales,
              y: { ...commonOpts.scales.y, min: 0, max: 100 },
            },
          },
        })
      );
    }

    // 4. Predicted vs Actual Movement class index (recent 25 evaluated)
    const paEl = document.getElementById("chart-pred-actual") as HTMLCanvasElement | null;
    if (paEl) {
      const recent = metrics.prediction_stats.recent.slice(-25);
      this.charts.push(
        new Chart(paEl, {
          type: "line",
          data: {
            labels: recent.map((_, i) => `${i + 1}`),
            datasets: [
              {
                label: "Predicted Class",
                data: recent.map((r) => r.predicted_class),
                borderColor: "#00e5ff",
                tension: 0.15,
              },
              {
                label: "Actual Class",
                data: recent.map((r) => (r.actual_class !== null ? r.actual_class : NaN)),
                borderColor: "#2ee59d",
                borderDash: [4, 3],
                tension: 0.15,
              },
            ],
          },
          options: {
            ...commonOpts,
            scales: {
              ...commonOpts.scales,
              y: { ...commonOpts.scales.y, min: 0, max: 8 },
            },
          },
        })
      );
    }

    // 5. Round-by-Round Live Accuracy
    const rpEl = document.getElementById("chart-round-perf") as HTMLCanvasElement | null;
    if (rpEl) {
      const pr = metrics.prediction_stats.per_round;
      this.charts.push(
        new Chart(rpEl, {
          type: "bar",
          data: {
            labels: pr.length > 0 ? pr.map((r) => `Round ${r.round_number}`) : ["No Data"],
            datasets: [
              {
                label: "Live Accuracy (%)",
                data: pr.length > 0 ? pr.map((r) => Number((r.accuracy * 100).toFixed(1))) : [0],
                backgroundColor: "#2ee59d",
              },
              {
                label: "Avg Confidence (%)",
                data: pr.length > 0 ? pr.map((r) => Number((r.avg_confidence * 100).toFixed(1))) : [0],
                backgroundColor: "#00e5ff",
              },
            ],
          },
          options: {
            ...commonOpts,
            scales: { ...commonOpts.scales, y: { ...commonOpts.scales.y, min: 0, max: 100 } },
          },
        })
      );
    }

    // 6. Movement Pattern Frequency
    const mfEl = document.getElementById("chart-move-freq") as HTMLCanvasElement | null;
    if (mfEl) {
      const keys = MOVEMENT_CLASSES.slice();
      this.charts.push(
        new Chart(mfEl, {
          type: "bar",
          data: {
            labels: keys.map((k) => k.slice(0, 7)),
            datasets: [
              {
                label: "Samples",
                data: keys.map((k) => metrics.movement_frequency[k] ?? 0),
                backgroundColor: "#38bdf8",
              },
            ],
          },
          options: commonOpts,
        })
      );
    }
  }
}
