import { useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { LoadState, NormalizedRunSummary, RunDescriptor } from "../../types/results";
import { EmptyState } from "../ui/EmptyState";
import { SectionHeader } from "../ui/SectionHeader";

interface RadiometricBiasScreenProps {
  runs: readonly RunDescriptor[];
  runStates: Record<string, LoadState<NormalizedRunSummary>>;
  className?: string;
}

const ROI_ORDER = [
  { key: "water_garda_north", label: "Water (Garda N)" },
  { key: "water_garda_south", label: "Water (Garda S)" },
  { key: "agri_po_west", label: "Agriculture (Po W)" },
  { key: "agri_po_east", label: "Agriculture (Po E)" },
  { key: "urban_verona_center", label: "Urban (Verona)" },
  { key: "urban_villafranca", label: "Urban (Villafranca)" },
] as const;

const METHOD_COLORS: Record<string, string> = {
  real_a1_gamma_nll: "#3B1C24",
  real_a1_refined: "#047857",
  real_a2_bias_mse: "#C59B27",
  real_a3_no_whitening: "#0F766E",
  real_a4_standard_mse: "#991B1B",
  baseline_sar2sar: "#1D4ED8",
  baseline_sar_cnn: "#6D28D9",
};

export function RadiometricBiasScreen({
  runs,
  runStates,
  className = "",
}: RadiometricBiasScreenProps) {
  const roiRuns = useMemo(() => {
    const out: NormalizedRunSummary[] = [];
    for (const desc of runs) {
      const st = runStates[desc.id];
      if (
        st?.status === "ready" &&
        st.data.runStatus === "ok" &&
        Object.keys(st.data.rois).length > 0
      ) {
        out.push(st.data);
      }
    }
    return out;
  }, [runs, runStates]);

  const [selectedIds, setSelectedIds] = useState<string[]>([
    "real_a1_gamma_nll",
    "real_a1_refined",
    "real_a2_bias_mse",
    "real_a4_standard_mse",
    "baseline_sar2sar",
  ]);

  const activeRuns = useMemo(
    () => roiRuns.filter((r) => selectedIds.includes(r.id)),
    [roiRuns, selectedIds]
  );

  const chartData = useMemo(() => {
    return ROI_ORDER.map((roi) => {
      const row: Record<string, string | number> = { roi: roi.label };
      for (const run of activeRuns) {
        const metrics = run.rois[roi.key];
        if (metrics) {
          row[run.id] = Number(metrics.RadiometricBias.toFixed(4));
        }
      }
      return row;
    });
  }, [activeRuns]);

  function toggleRun(id: string) {
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
    );
  }

  if (roiRuns.length === 0) {
    return (
      <section id="panel-bias" aria-label="Radiometric bias" className={className}>
        <SectionHeader
          title="Radiometric bias by ROI"
          description="Mean reflectivity ratio E[R_hat]/R across annotated water, agriculture, and urban ROIs."
        />
        <EmptyState
          kind="missing"
          title="No ROI radiometric bias data found"
          message="Run real-scene evaluation with --roi-geojson to generate per-ROI bias metrics."
          command="python evaluate.py --checkpoint checkpoints/real_s1/real_a1_gamma_nll/best.pt --test-dir data/processed/patches_real_grd/test --test-index data/processed/patches_real_grd/test_patch_index.json --roi-geojson experiments/real_s1/rois.geojson --L 5 --output results/real_a1_gamma_nll.json"
        />
      </section>
    );
  }

  const waterSummary = activeRuns
    .map((r) => {
      const mw = r.rois["mean_water"]?.RadiometricBias;
      return mw !== undefined ? `${r.label}: water=${mw.toFixed(4)}` : null;
    })
    .filter(Boolean)
    .join(" | ");

  return (
    <section id="panel-bias" aria-label="Radiometric bias" className={className}>
      <SectionHeader
        title="Radiometric bias by ROI"
        description="Mean intensity preservation ratio E[R_hat]/R across Lake Garda water, Po Valley agriculture, and Verona urban ROIs against the ideal target 1.0."
      />

      <div className="chart-card">
        <div className="checkbox-row" role="group" aria-label="Methods displayed in ROI chart">
          {roiRuns.map((run) => (
            <label key={run.id} className="checkbox-label">
              <input
                type="checkbox"
                checked={selectedIds.includes(run.id)}
                onChange={() => toggleRun(run.id)}
              />
              <span>{run.label}</span>
            </label>
          ))}
        </div>

        <div className="summary-callout">
          <strong>Ideal target = 1.0000 (within ±5% = 0.95–1.05):</strong>{" "}
          {waterSummary || "Select at least one run above to compare."}
        </div>

        <div className="chart-container">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData} margin={{ top: 16, right: 24, left: 8, bottom: 12 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#D9CEBA" />
              <XAxis dataKey="roi" />
              <YAxis domain={[0, "auto"]} />
              <Tooltip />
              <Legend />
              <ReferenceLine
                y={1.0}
                stroke="#18181B"
                strokeWidth={2}
                strokeDasharray="6 4"
                label={{ value: "Ideal (1.0)", position: "right", fill: "#18181B" }}
              />
              {activeRuns.map((run) => (
                <Bar
                  key={run.id}
                  dataKey={run.id}
                  name={run.label}
                  fill={METHOD_COLORS[run.id] ?? "#52525B"}
                  isAnimationActive={false}
                />
              ))}
            </BarChart>
          </ResponsiveContainer>
        </div>

        <details className="details-fallback" open>
          <summary>Data table fallback (E[R_hat]/R per ROI)</summary>
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th scope="col">ROI</th>
                  {activeRuns.map((r) => (
                    <th key={r.id} scope="col">
                      {`${r.label} (E[R_hat]/R)`}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {ROI_ORDER.map((roi) => (
                  <tr key={roi.key}>
                    <td>{roi.label}</td>
                    {activeRuns.map((r) => {
                      const val = r.rois[roi.key]?.RadiometricBias;
                      return (
                        <td key={r.id} className="num-cell">
                          {val !== undefined ? val.toFixed(4) : "—"}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      </div>
    </section>
  );
}
