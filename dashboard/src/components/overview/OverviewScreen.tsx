import mviLabLogo from "../../assets/mvi-lab-logo.png";
import type { LoadState, NormalizedRunSummary, RunDescriptor } from "../../types/results";
import { Badge } from "../ui/Badge";
import { EmptyState } from "../ui/EmptyState";
import { SectionHeader } from "../ui/SectionHeader";

interface OverviewScreenProps {
  runs: readonly RunDescriptor[];
  selectedRunId: string;
  onSelectRun: (runId: string) => void;
  runState: LoadState<NormalizedRunSummary>;
  className?: string;
}

function formatMetric(value: number | null, digits = 4, fallback = "N/A"): string {
  if (value === null || !Number.isFinite(value)) return fallback;
  return value.toFixed(digits);
}

export function OverviewScreen({
  runs,
  selectedRunId,
  onSelectRun,
  runState,
  className = "",
}: OverviewScreenProps) {
  const selector = (
    <div className="control-group">
      <label htmlFor="overview-run-select" className="control-label">
        Evaluation run
      </label>
      <select
        id="overview-run-select"
        className="select-input"
        value={selectedRunId}
        onChange={(e) => onSelectRun(e.target.value)}
      >
        {runs.map((r) => (
          <option key={r.id} value={r.id}>
            {r.label}
          </option>
        ))}
      </select>
    </div>
  );

  return (
    <section
      id="panel-overview"
      aria-label="Run overview"
      className={className}
    >
      <div className="hero-banner" aria-label="Research lab hero">
        <div className="hero-logo-frame">
          <img
            src={mviLabLogo}
            alt="Machine Vision and Intelligence Lab (MVI) logo"
            className="hero-logo-img"
          />
        </div>
        <div className="hero-copy">
          <div className="hero-eyebrow">
            <Badge variant="burgundy">Machine Vision &amp; Intelligence Lab</Badge>
            <Badge variant="accent">NIT Jamshedpur · CS1503</Badge>
          </div>
          <h2 className="hero-title">
            Self-Supervised SAR Despeckling with Exact Gamma-Statistics
          </h2>
          <p className="hero-desc">
            Bias-corrected Noise2Noise MSE, exact Gamma NLL intensity loss, and spectral whitening
            for spatially correlated Sentinel-1 SLC and GRD imagery.
          </p>
        </div>
      </div>

      <SectionHeader
        title="Run overview"
        description="Headline despeckling metrics, radiometric fidelity, and reproducibility provenance loaded directly from results JSON."
        actions={selector}
      />

      {runState.status === "loading" && (
        <EmptyState
          kind="loading"
          title="Loading evaluation results"
          message="Fetching metrics from results JSON..."
        />
      )}

      {runState.status === "missing" && (
        <EmptyState
          kind="missing"
          title={`Missing file: results/${runState.fileName}`}
          message="This evaluation artifact has not been generated yet."
          command={runState.command}
        />
      )}

      {runState.status === "error" && (
        <EmptyState
          kind="error"
          title={`Invalid result file: results/${runState.fileName}`}
          message={runState.message}
        />
      )}

      {runState.status === "ready" && (
        <div className="grid-12">
          <article className="overview-spotlight col-span-7" aria-label="Primary metrics">
            <div className="app-title-row">
              <h3>{runState.data.label}</h3>
              <Badge variant="accent">{`${runState.data.nPatches} patches`}</Badge>
            </div>

            {runState.data.runStatus !== "ok" ? (
              <div className="summary-callout" role="status">
                <strong>{runState.data.runStatus}</strong>
                {runState.data.statusReason ? ` — ${runState.data.statusReason}` : ""}
              </div>
            ) : (
              <>
                <div className="overview-primary-metric">
                  <div>
                    <div className="metric-cell-label">
                      {`${runState.data.enlLabel} (read beside edge metric)`}
                    </div>
                    <div className="overview-primary-number">
                      {formatMetric(runState.data.enl, 2)}
                    </div>
                  </div>
                  <div>
                    <div className="metric-cell-label">{runState.data.edgeMetricLabel}</div>
                    <div className="overview-primary-number">
                      {formatMetric(runState.data.epi, 4)}
                    </div>
                  </div>
                  <div>
                    <div className="metric-cell-label">Radiometric bias (E[R_hat]/R)</div>
                    <div className="overview-primary-number">
                      {formatMetric(runState.data.radBias, 4)}
                    </div>
                  </div>
                </div>

                <div className="overview-secondary-strip">
                  <div className="metric-cell">
                    <span className="metric-cell-label">PSNR (dB)</span>
                    <span className="metric-cell-value">
                      {formatMetric(runState.data.psnr, 2, "N/A (no clean ref)")}
                    </span>
                    <span className="metric-cell-sub">Synthetic reference only</span>
                  </div>

                  <div className="metric-cell">
                    <span className="metric-cell-label">SSIM</span>
                    <span className="metric-cell-value">
                      {formatMetric(runState.data.ssim, 4, "N/A (no clean ref)")}
                    </span>
                    <span className="metric-cell-sub">Synthetic reference only</span>
                  </div>

                  <div className="metric-cell">
                    <span className="metric-cell-label">Ratio mean</span>
                    <span className="metric-cell-value">
                      {formatMetric(runState.data.ratioMean, 4)}
                    </span>
                    <span className="metric-cell-sub">
                      {runState.data.ratioEnl !== null
                        ? `Ratio ENL ${runState.data.ratioEnl.toFixed(2)} vs L=${runState.data.noisyL ?? "?"}`
                        : "Speckle ratio"}
                    </span>
                  </div>

                  <div className="metric-cell">
                    <span className="metric-cell-label">Ratio struct corr</span>
                    <span className="metric-cell-value">
                      {formatMetric(runState.data.ratioGradCorr, 4, "—")}
                    </span>
                    <span className="metric-cell-sub">Near 0 if no edges removed</span>
                  </div>
                </div>
              </>
            )}
          </article>

          <aside className="provenance-panel col-span-5" aria-label="Run provenance and configuration">
            <h3>Provenance &amp; configuration</h3>

            <dl className="kv-list">
              <dt>Result file</dt>
              <dd>{`results/${runState.data.fileName}`}</dd>
              <dt>Git commit</dt>
              <dd>{runState.data.gitCommit ?? "Not recorded in synthetic JSON"}</dd>
            </dl>

            {Object.keys(runState.data.config).length > 0 ? (
              <div className="config-table-wrap">
                <table className="config-table">
                  <thead>
                    <tr>
                      <th scope="col">Parameter</th>
                      <th scope="col">Value</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(runState.data.config).map(([key, val]) => (
                      <tr key={key}>
                        <td>{key}</td>
                        <td>{val === null ? "null" : String(val)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="section-desc">
                No embedded config dictionary in this legacy JSON file.
              </p>
            )}
          </aside>
        </div>
      )}
    </section>
  );
}
