import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { ExperimentTableScreen } from "../components/experiments/ExperimentTableScreen";
import { RUN_REGISTRY } from "../lib/dataLoader";
import type { LoadState, NormalizedRunSummary } from "../types/results";

function makeRun(
  id: string,
  label: string,
  kind: NormalizedRunSummary["kind"],
  enl: number,
  radBias: number,
  runStatus = "ok",
  statusReason: string | null = null,
  psnr: number | null = null,
  ssim: number | null = null
): NormalizedRunSummary {
  return {
    id,
    label,
    kind,
    fileName: `${id}.json`,
    runStatus,
    statusReason,
    nPatches: kind === "synthetic" ? 20 : 1482,
    noisyL: kind === "synthetic" ? 1 : 5,
    enl,
    enlLabel: kind === "synthetic" ? "ENL" : "Water ROI ENL",
    psnr,
    ssim,
    epi: 0.96,
    edgeMetricLabel: kind === "synthetic" ? "Gradient Corr" : "Touzi EPI",
    gradRatioLegacy: 0.51,
    radBias,
    ratioMean: 0.99,
    ratioEnl: kind === "synthetic" ? 1.0 : 9.1,
    ratioGradCorr: 0.01,
    gitCommit: "abc",
    config: {},
    rois: {},
  };
}

describe("ExperimentTableScreen", () => {
  it("groups by dataset, marks Best per group only, and hides numbers for excluded runs", async () => {
    const user = userEvent.setup();
    const states: Record<string, LoadState<NormalizedRunSummary>> = {
      real_a1_gamma_nll: {
        status: "ready",
        data: makeRun("real_a1_gamma_nll", "Ours A1", "real_grd", 449.0, 0.9273),
      },
      real_a3_no_whitening: {
        status: "ready",
        data: makeRun(
          "real_a3_no_whitening",
          "Ablation A3 (GRD)",
          "real_grd",
          449.0,
          0.9273,
          "not applicable",
          "Whitening applies to complex SLC only"
        ),
      },
      real_a4_standard_mse: {
        status: "ready",
        data: makeRun("real_a4_standard_mse", "Ablation A4", "real_grd", 131.75, 0.7664),
      },
      gamma_nll_L1: {
        status: "ready",
        data: makeRun("gamma_nll_L1", "Synth A1", "synthetic", 28.28, 1.045, "ok", null, 21.01, 0.4566),
      },
    };

    render(
      <ExperimentTableScreen runs={RUN_REGISTRY} runStates={states} />
    );

    // Distinct dataset tables & PSNR/SSIM footnote
    const grdTable = screen.getByRole("table", { name: /Real GRD/i });
    const synthTable = screen.getByRole("table", { name: /Synthetic L=1/i });
    expect(within(grdTable).getByText("not applicable")).toBeInTheDocument();
    expect(within(synthTable).getAllByText("Best").length).toBeGreaterThan(0);
    expect(screen.getByText(/PSNR and SSIM exist only for synthetic/i)).toBeInTheDocument();

    // Units present in headers and ENL placed next to edge metric
    expect(within(grdTable).getByRole("columnheader", { name: /ENL \(looks\)/i })).toBeInTheDocument();
    expect(within(grdTable).getByRole("columnheader", { name: /Touzi EPI \/ Grad corr/i })).toBeInTheDocument();

    // Initially sorted descending by ENL -> Ours A1 first
    let grdRows = within(grdTable).getAllByRole("row").slice(1);
    expect(grdRows[0]).toHaveTextContent("Ours A1");
    expect(within(grdRows[0]!).getAllByText("Best").length).toBeGreaterThan(0);

    // Click ENL sort button -> toggles ascending -> Ablation A4 first (excluded row stays at bottom)
    await user.click(within(grdTable).getByRole("button", { name: /ENL \(looks\)/i }));
    grdRows = within(grdTable).getAllByRole("row").slice(1);
    expect(grdRows[0]).toHaveTextContent("Ablation A4");

    // Scope selector filters cleanly
    const scopeSelect = screen.getByLabelText(/Dataset scope/i);
    await user.selectOptions(scopeSelect, "synthetic");
    expect(screen.queryByRole("table", { name: /Real GRD/i })).not.toBeInTheDocument();
  });
});
