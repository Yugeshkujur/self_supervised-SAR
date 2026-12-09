import { useMemo, useState } from "react";
import type { LoadState, NormalizedRunSummary, RunDescriptor } from "../../types/results";
import { Badge } from "../ui/Badge";
import { EmptyState } from "../ui/EmptyState";
import { SectionHeader } from "../ui/SectionHeader";

type SortColumn =
  | "label"
  | "enl"
  | "epi"
  | "radBias"
  | "ratioMean"
  | "ratioEnl"
  | "psnr"
  | "ssim"
  | "nPatches";

type SortDirection = "asc" | "desc";
type ScopeFilter = "all" | "real" | "synthetic";
type DatasetGroupId = "synthetic" | "real_grd" | "real_slc";

interface ExperimentTableScreenProps {
  runs: readonly RunDescriptor[];
  runStates: Record<string, LoadState<NormalizedRunSummary>>;
  className?: string;
}

const GROUP_META: ReadonlyArray<{
  id: DatasetGroupId;
  title: string;
  subtitle: string;
}> = [
  {
    id: "real_grd",
    title: "Real GRD (Sentinel-1 IW GRDH, L=5)",
    subtitle: "Held-out scene 2024-08-25 (1,482 patches). Homogeneous ROIs used for Rad. bias; edge ROIs used for Touzi EPI.",
  },
  {
    id: "real_slc",
    title: "Real SLC (Sentinel-1 IW2 SLC, L=1)",
    subtitle: "60 complex single-look IW2 patches (no-reference evaluation).",
  },
  {
    id: "synthetic",
    title: "Synthetic L=1 (SEN12MS)",
    subtitle: "20 clean-reference patches with known ground truth R (PSNR, SSIM, and Gradient Corr available).",
  },
];

function groupOfKind(kind: NormalizedRunSummary["kind"]): DatasetGroupId {
  if (kind === "synthetic") return "synthetic";
  if (kind === "baseline_slc") return "real_slc";
  return "real_grd";
}

function distFromOne(v: number | null): number {
  return v === null || !Number.isFinite(v) ? Number.POSITIVE_INFINITY : Math.abs(v - 1.0);
}

function distFromTarget(v: number | null, target: number | null): number {
  if (v === null || target === null || !Number.isFinite(v) || !Number.isFinite(target)) {
    return Number.POSITIVE_INFINITY;
  }
  return Math.abs(v - target);
}

function computeGroupBestIds(rows: NormalizedRunSummary[]) {
  const valid = rows.filter((r) => r.runStatus === "ok");
  const bestEnl = valid.reduce<NormalizedRunSummary | null>(
    (best, cur) => ((cur.enl ?? -Infinity) > (best?.enl ?? -Infinity) ? cur : best),
    null
  );
  const bestEpi = valid.reduce<NormalizedRunSummary | null>(
    (best, cur) => (distFromOne(cur.epi) < distFromOne(best?.epi ?? null) ? cur : best),
    null
  );
  const bestBias = valid.reduce<NormalizedRunSummary | null>(
    (best, cur) => (distFromOne(cur.radBias) < distFromOne(best?.radBias ?? null) ? cur : best),
    null
  );
  const bestRatio = valid.reduce<NormalizedRunSummary | null>(
    (best, cur) => (distFromOne(cur.ratioMean) < distFromOne(best?.ratioMean ?? null) ? cur : best),
    null
  );
  const bestRatioEnl = valid.reduce<NormalizedRunSummary | null>(
    (best, cur) =>
      distFromTarget(cur.ratioEnl, cur.noisyL) <
      distFromTarget(best?.ratioEnl ?? null, best?.noisyL ?? null)
        ? cur
        : best,
    null
  );
  const bestPsnr = valid.reduce<NormalizedRunSummary | null>(
    (best, cur) => ((cur.psnr ?? -Infinity) > (best?.psnr ?? -Infinity) ? cur : best),
    null
  );
  const bestSsim = valid.reduce<NormalizedRunSummary | null>(
    (best, cur) => ((cur.ssim ?? -Infinity) > (best?.ssim ?? -Infinity) ? cur : best),
    null
  );

  return {
    enl: bestEnl?.id ?? null,
    epi: bestEpi?.id ?? null,
    radBias: bestBias?.id ?? null,
    ratioMean: bestRatio?.id ?? null,
    ratioEnl: bestRatioEnl?.id ?? null,
    psnr: bestPsnr?.id ?? null,
    ssim: bestSsim?.id ?? null,
  };
}

export function ExperimentTableScreen({
  runs,
  runStates,
  className = "",
}: ExperimentTableScreenProps) {
  const [sortCol, setSortCol] = useState<SortColumn>("enl");
  const [sortDir, setSortDir] = useState<SortDirection>("desc");
  const [scope, setScope] = useState<ScopeFilter>("all");

  const readyRows = useMemo(() => {
    const list: NormalizedRunSummary[] = [];
    for (const desc of runs) {
      const st = runStates[desc.id];
      if (st?.status === "ready") {
        if (scope === "real" && st.data.kind === "synthetic") continue;
        if (scope === "synthetic" && st.data.kind !== "synthetic") continue;
        list.push(st.data);
      }
    }
    return list;
  }, [runs, runStates, scope]);

  const missingOrErrored = useMemo(() => {
    return runs
      .map((desc) => ({ desc, state: runStates[desc.id] }))
      .filter((x) => x.state && (x.state.status === "missing" || x.state.status === "error"));
  }, [runs, runStates]);

  const groupedTables = useMemo(() => {
    return GROUP_META.map((group) => {
      const rows = readyRows.filter((r) => groupOfKind(r.kind) === group.id);
      const sorted = [...rows].sort((a, b) => {
        if (a.runStatus !== "ok" && b.runStatus === "ok") return 1;
        if (a.runStatus === "ok" && b.runStatus !== "ok") return -1;
        if (sortCol === "label") {
          return sortDir === "asc"
            ? a.label.localeCompare(b.label)
            : b.label.localeCompare(a.label);
        }
        const va = a[sortCol];
        const vb = b[sortCol];
        if (va === null && vb === null) return 0;
        if (va === null) return 1;
        if (vb === null) return -1;
        return sortDir === "asc" ? va - vb : vb - va;
      });
      return {
        ...group,
        rows: sorted,
        bestIds: computeGroupBestIds(sorted),
      };
    }).filter((g) => g.rows.length > 0);
  }, [readyRows, sortCol, sortDir]);

  function toggleSort(col: SortColumn) {
    if (sortCol === col) {
      setSortDir((prev) => (prev === "asc" ? "desc" : "asc"));
    } else {
      setSortCol(col);
      setSortDir(col === "label" ? "asc" : "desc");
    }
  }

  function ariaSortFor(col: SortColumn): "ascending" | "descending" | "none" {
    if (sortCol !== col) return "none";
    return sortDir === "asc" ? "ascending" : "descending";
  }

  function sortIndicator(col: SortColumn): string {
    if (sortCol !== col) return "↕";
    return sortDir === "asc" ? "↑" : "↓";
  }

  if (readyRows.length === 0) {
    return (
      <section id="panel-experiments" aria-label="Experiment table" className={className}>
        <SectionHeader
          title="Experiment & baseline comparison"
          description="Ablations A1–A4 and published baselines grouped by dataset."
        />
        <EmptyState
          kind="missing"
          title="No experiment results loaded"
          message="Run evaluation scripts to populate results/*.json."
          command="python evaluate.py --checkpoint checkpoints/real_s1/real_a1_gamma_nll/best.pt --test-dir data/processed/patches_real_grd/test --L 5 --output results/real_a1_gamma_nll.json"
        />
      </section>
    );
  }

  return (
    <section id="panel-experiments" aria-label="Experiment table" className={className}>
      <SectionHeader
        title="Experiment & baseline comparison"
        description="Grouped by dataset; Best badges are computed strictly within each dataset group and exclude non-applicable / non-reproduced rows."
        actions={
          <div className="checkbox-row">
            <div className="control-group">
              <label htmlFor="exp-scope-select" className="control-label">
                Dataset scope
              </label>
              <select
                id="exp-scope-select"
                className="select-input"
                value={scope}
                onChange={(e) => setScope(e.target.value as ScopeFilter)}
              >
                <option value="all">All runs (Real + Synthetic)</option>
                <option value="real">Real Sentinel-1 (GRD / SLC)</option>
                <option value="synthetic">Synthetic L=1 (PSNR / SSIM)</option>
              </select>
            </div>
            <Badge variant="burgundy">{`${readyRows.length} runs loaded`}</Badge>
          </div>
        }
      />

      <div className="summary-callout">
        <strong>Note on ENL vs. edge preservation:</strong> ENL alone rewards over-smoothing — always inspect <strong>ENL (looks)</strong> right beside the edge metric (<strong>Touzi EPI</strong> on real SAR edge ROIs, <strong>Gradient Corr</strong> on synthetic data). Ratio-image ENL should be compared against the noisy input&apos;s look count <code>noisy_L</code>.
      </div>

      {groupedTables.map((group) => (
        <div key={group.id} style={{ marginBottom: "1.75rem" }}>
          <div style={{ marginBottom: "0.5rem" }}>
            <h3 style={{ margin: 0 }}>{group.title}</h3>
            <p className="section-desc" style={{ margin: "0.2rem 0 0" }}>
              {group.subtitle}
            </p>
          </div>

          <div className="table-scroll">
            <table className="data-table" aria-label={group.title}>
              <thead>
                <tr>
                  <th scope="col" aria-sort={ariaSortFor("label")}>
                    <button type="button" className="sort-btn" onClick={() => toggleSort("label")}>
                      {`Method / run ${sortIndicator("label")}`}
                    </button>
                  </th>
                  <th scope="col" aria-sort={ariaSortFor("enl")}>
                    <button type="button" className="sort-btn" onClick={() => toggleSort("enl")}>
                      {`ENL (looks) ${sortIndicator("enl")}`}
                    </button>
                  </th>
                  <th scope="col" aria-sort={ariaSortFor("epi")}>
                    <button type="button" className="sort-btn" onClick={() => toggleSort("epi")}>
                      {`Touzi EPI / Grad corr ${sortIndicator("epi")}`}
                    </button>
                  </th>
                  <th scope="col" aria-sort={ariaSortFor("radBias")}>
                    <button type="button" className="sort-btn" onClick={() => toggleSort("radBias")}>
                      {`Rad. bias (E[R_hat]/R) ${sortIndicator("radBias")}`}
                    </button>
                  </th>
                  <th scope="col" aria-sort={ariaSortFor("ratioMean")}>
                    <button type="button" className="sort-btn" onClick={() => toggleSort("ratioMean")}>
                      {`Ratio mean (I/R_hat) ${sortIndicator("ratioMean")}`}
                    </button>
                  </th>
                  <th scope="col" aria-sort={ariaSortFor("ratioEnl")}>
                    <button type="button" className="sort-btn" onClick={() => toggleSort("ratioEnl")}>
                      {`Ratio ENL (vs L) ${sortIndicator("ratioEnl")}`}
                    </button>
                  </th>
                  <th scope="col" aria-sort={ariaSortFor("psnr")}>
                    <button type="button" className="sort-btn" onClick={() => toggleSort("psnr")}>
                      {`PSNR (dB) ${sortIndicator("psnr")}`}
                    </button>
                  </th>
                  <th scope="col" aria-sort={ariaSortFor("ssim")}>
                    <button type="button" className="sort-btn" onClick={() => toggleSort("ssim")}>
                      {`SSIM (0–1) ${sortIndicator("ssim")}`}
                    </button>
                  </th>
                  <th scope="col" aria-sort={ariaSortFor("nPatches")}>
                    <button type="button" className="sort-btn" onClick={() => toggleSort("nPatches")}>
                      {`Patches (count) ${sortIndicator("nPatches")}`}
                    </button>
                  </th>
                </tr>
              </thead>
              <tbody>
                {group.rows.map((row) => {
                  const isExcluded = row.runStatus !== "ok";
                  if (isExcluded) {
                    return (
                      <tr key={row.id}>
                        <td>{row.label}</td>
                        <td colSpan={7}>
                          <Badge variant="burgundy">{row.runStatus}</Badge>
                          {row.statusReason ? ` — ${row.statusReason}` : ""}
                        </td>
                        <td className="num-cell">{row.nPatches}</td>
                      </tr>
                    );
                  }
                  return (
                    <tr key={row.id}>
                      <td>{row.label}</td>
                      <td className="num-cell">
                        {row.enl !== null ? (
                          <span className={group.bestIds.enl === row.id ? "cell-best" : ""}>
                            {row.enl.toFixed(2)}
                            {group.bestIds.enl === row.id ? <Badge variant="accent">Best</Badge> : null}
                          </span>
                        ) : (
                          "—"
                        )}
                      </td>
                      <td className="num-cell">
                        {row.epi !== null ? (
                          <span className={group.bestIds.epi === row.id ? "cell-best" : ""}>
                            {row.epi.toFixed(4)}
                            {group.bestIds.epi === row.id ? <Badge variant="accent">Best</Badge> : null}
                          </span>
                        ) : (
                          "—"
                        )}
                      </td>
                      <td className="num-cell">
                        {row.radBias !== null ? (
                          <span className={group.bestIds.radBias === row.id ? "cell-best" : ""}>
                            {row.radBias.toFixed(4)}
                            {group.bestIds.radBias === row.id ? <Badge variant="accent">Best</Badge> : null}
                          </span>
                        ) : (
                          "—"
                        )}
                      </td>
                      <td className="num-cell">
                        {row.ratioMean !== null ? (
                          <span className={group.bestIds.ratioMean === row.id ? "cell-best" : ""}>
                            {row.ratioMean.toFixed(4)}
                            {group.bestIds.ratioMean === row.id ? <Badge variant="accent">Best</Badge> : null}
                          </span>
                        ) : (
                          "—"
                        )}
                      </td>
                      <td className="num-cell">
                        {row.ratioEnl !== null ? (
                          <span className={group.bestIds.ratioEnl === row.id ? "cell-best" : ""}>
                            {`${row.ratioEnl.toFixed(2)}${row.noisyL !== null ? ` (L=${row.noisyL})` : ""}`}
                            {group.bestIds.ratioEnl === row.id ? <Badge variant="accent">Best</Badge> : null}
                          </span>
                        ) : (
                          "—"
                        )}
                      </td>
                      <td className="num-cell">
                        {row.psnr !== null ? (
                          <span className={group.bestIds.psnr === row.id ? "cell-best" : ""}>
                            {row.psnr.toFixed(2)}
                            {group.bestIds.psnr === row.id ? <Badge variant="accent">Best</Badge> : null}
                          </span>
                        ) : (
                          "N/A (no ref)"
                        )}
                      </td>
                      <td className="num-cell">
                        {row.ssim !== null ? (
                          <span className={group.bestIds.ssim === row.id ? "cell-best" : ""}>
                            {row.ssim.toFixed(4)}
                            {group.bestIds.ssim === row.id ? <Badge variant="accent">Best</Badge> : null}
                          </span>
                        ) : (
                          "N/A (no ref)"
                        )}
                      </td>
                      <td className="num-cell">{row.nPatches}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      ))}

      <p className="section-desc" style={{ marginTop: "0.75rem" }}>
        <strong>Footnote:</strong> PSNR and SSIM exist only for synthetic experiments with clean ground-truth reflectivity R; real Sentinel-1 GRD and SLC rows cannot compute clean-reference metrics and display N/A (no ref).
      </p>

      {missingOrErrored.length > 0 && (
        <div className="empty-state" role="status">
          <h3 className="empty-state-title">Missing or invalid result files</h3>
          {missingOrErrored.map(({ desc, state }) => (
            <p key={desc.id}>
              {state?.status === "missing"
                ? `No data found: run ${state.command}`
                : state?.status === "error"
                  ? state.message
                  : ""}
            </p>
          ))}
        </div>
      )}
    </section>
  );
}
