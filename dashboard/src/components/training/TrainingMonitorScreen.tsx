import { useMemo, useState } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { LoadState, TrainingLogDescriptor, TrainingLogRun } from "../../types/results";
import { EmptyState } from "../ui/EmptyState";
import { SectionHeader } from "../ui/SectionHeader";

interface TrainingMonitorScreenProps {
  logRegistry: readonly TrainingLogDescriptor[];
  logStates: Record<string, LoadState<TrainingLogRun>>;
  className?: string;
}

type CurveKind = "valLoss" | "trainLoss";

export function TrainingMonitorScreen({
  logRegistry,
  logStates,
  className = "",
}: TrainingMonitorScreenProps) {
  const [primaryRunId, setPrimaryRunId] = useState<string>(
    logRegistry[0]?.id ?? "real_a1_gamma_nll"
  );
  const [overlayIds, setOverlayIds] = useState<string[]>(() =>
    logRegistry.map((r) => r.id)
  );
  const [curveKind, setCurveKind] = useState<CurveKind>("valLoss");

  const readyLogs = useMemo(() => {
    const out: TrainingLogRun[] = [];
    for (const desc of logRegistry) {
      const st = logStates[desc.id];
      if (st?.status === "ready") out.push(st.data);
    }
    return out;
  }, [logRegistry, logStates]);

  const primaryState = logStates[primaryRunId];

  const activeRuns = useMemo(() => {
    const selected = new Set([primaryRunId, ...overlayIds]);
    return readyLogs.filter((r) => selected.has(r.id));
  }, [readyLogs, primaryRunId, overlayIds]);

  const chartData = useMemo(() => {
    const maxEp = Math.max(0, ...activeRuns.map((r) => r.epochs.length));
    const rows: Array<Record<string, number>> = [];
    for (let ep = 1; ep <= maxEp; ep++) {
      const row: Record<string, number> = { epoch: ep };
      for (const run of activeRuns) {
        const pt = run.epochs.find((p) => p.epoch === ep);
        if (pt) {
          row[run.id] = curveKind === "valLoss" ? pt.valLoss : pt.trainLoss;
        }
      }
      rows.push(row);
    }
    return rows;
  }, [activeRuns, curveKind]);

  function toggleOverlay(id: string) {
    setOverlayIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
    );
  }

  return (
    <section id="panel-training" aria-label="Training monitor" className={className}>
      <SectionHeader
        title="Training monitor"
        description="Epoch-by-epoch training and validation loss parsed directly from train.py stdout logs."
      />

      <div className="viewer-controls">
        <div className="control-group">
          <label htmlFor="training-run-select" className="control-label">
            Primary run
          </label>
          <select
            id="training-run-select"
            className="select-input"
            value={primaryRunId}
            onChange={(e) => setPrimaryRunId(e.target.value)}
          >
            {logRegistry.map((r) => (
              <option key={r.id} value={r.id}>
                {r.label}
              </option>
            ))}
          </select>
        </div>

        <div className="control-group">
          <label htmlFor="training-metric-select" className="control-label">
            Curve metric
          </label>
          <select
            id="training-metric-select"
            className="select-input"
            value={curveKind}
            onChange={(e) => setCurveKind(e.target.value as CurveKind)}
          >
            <option value="valLoss">Validation loss</option>
            <option value="trainLoss">Training loss</option>
          </select>
        </div>
      </div>

      {primaryState?.status === "loading" && (
        <EmptyState
          kind="loading"
          title="Loading training logs"
          message="Reading epoch loss records..."
        />
      )}

      {primaryState?.status === "missing" && (
        <EmptyState
          kind="missing"
          title={`Missing training log: ${primaryState.fileName}`}
          message="No log file exists for the selected run."
          command={primaryState.command}
        />
      )}

      {primaryState?.status === "error" && (
        <EmptyState
          kind="error"
          title={`Invalid training log: ${primaryState.fileName}`}
          message={primaryState.message}
        />
      )}

      {readyLogs.length > 0 && (
        <div className="chart-card">
          <div className="checkbox-row" role="group" aria-label="Overlay runs">
            {readyLogs.map((run) => (
              <label key={run.id} className="checkbox-label">
                <input
                  type="checkbox"
                  checked={overlayIds.includes(run.id) || run.id === primaryRunId}
                  disabled={run.id === primaryRunId}
                  onChange={() => toggleOverlay(run.id)}
                />
                <span>{run.label}</span>
              </label>
            ))}
          </div>

          <div className="summary-callout">
            {activeRuns
              .map(
                (r) =>
                  `${r.label}: best val=${r.bestValLoss.toFixed(5)} at epoch ${r.bestEpoch}/${r.epochs.length}`
              )
              .join(" | ")}
          </div>

          <div className="chart-container">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chartData} margin={{ top: 12, right: 24, left: 8, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#D9CEBA" />
                <XAxis
                  dataKey="epoch"
                  label={{ value: "Epoch", position: "insideBottom", offset: -4 }}
                />
                <YAxis />
                <Tooltip />
                <Legend />
                {activeRuns.map((run) => (
                  <Line
                    key={run.id}
                    type="monotone"
                    dataKey={run.id}
                    name={run.label}
                    stroke={run.color}
                    strokeWidth={2.5}
                    dot={{ r: 3 }}
                    isAnimationActive={false}
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>

          <details className="details-fallback">
            <summary>Data table fallback (epoch-by-epoch loss)</summary>
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th scope="col">Epoch</th>
                    {activeRuns.map((r) => (
                      <th key={r.id} scope="col">
                        {`${r.label} (${curveKind === "valLoss" ? "val" : "train"})`}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {chartData.map((row) => (
                    <tr key={row["epoch"]}>
                      <td className="num-cell">{row["epoch"]}</td>
                      {activeRuns.map((r) => (
                        <td key={r.id} className="num-cell">
                          {row[r.id] !== undefined ? row[r.id]!.toFixed(5) : "—"}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
        </div>
      )}
    </section>
  );
}
