import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { RadiometricBiasScreen } from "../components/bias/RadiometricBiasScreen";
import { TrainingMonitorScreen } from "../components/training/TrainingMonitorScreen";
import { RUN_REGISTRY } from "../lib/dataLoader";
import { LOG_REGISTRY, parseTrainingLog } from "../lib/logParser";
import type { LoadState, NormalizedRunSummary, TrainingLogRun } from "../types/results";

describe("logParser and TrainingMonitorScreen", () => {
  it("parses train.py epoch stdout lines and computes best epoch", () => {
    const raw = [
      "Device: cuda",
      "Epoch   1/20 | train=-4.17338 | val=-5.71883 | 98.0s",
      "Epoch   2/20 | train=-5.79051 | val=-6.57865 | 96.2s",
    ].join("\n");

    const parsed = parseTrainingLog(raw, LOG_REGISTRY[0]!);
    expect(parsed.epochs).toHaveLength(2);
    expect(parsed.bestEpoch).toBe(2);
    expect(parsed.bestValLoss).toBeCloseTo(-6.57865);
  });

  it("renders summary and data-table fallback for training curves", () => {
    const logRun: TrainingLogRun = {
      id: "real_a1_gamma_nll",
      label: "Ours A1 — Gamma NLL",
      fileName: "real_a1_gamma_nll.log",
      color: "#3B1C24",
      epochs: [
        { epoch: 1, maxEpochs: 20, trainLoss: -4.17, valLoss: -5.72, elapsedSec: 98 },
      ],
      bestEpoch: 1,
      bestValLoss: -5.72,
    };
    const logStates: Record<string, LoadState<TrainingLogRun>> = {
      real_a1_gamma_nll: { status: "ready", data: logRun },
    };

    render(
      <TrainingMonitorScreen
        logRegistry={LOG_REGISTRY.slice(0, 1)}
        logStates={logStates}
      />
    );

    expect(screen.getByText(/best val=-5\.72000 at epoch 1\/1/i)).toBeInTheDocument();
    expect(
      screen.getByText(/Data table fallback \(epoch-by-epoch loss\)/i)
    ).toBeInTheDocument();
  });
});

describe("RadiometricBiasScreen", () => {
  it("renders ROI radiometric bias summary and data-table fallback", () => {
    const states: Record<string, LoadState<NormalizedRunSummary>> = {
      real_a1_gamma_nll: {
        status: "ready",
        data: {
          id: "real_a1_gamma_nll",
          label: "Ours A1",
          kind: "real_grd",
          fileName: "real_a1_gamma_nll.json",
          runStatus: "ok",
          statusReason: null,
          nPatches: 1482,
          noisyL: 5,
          enl: 449,
          enlLabel: "Water ROI ENL",
          psnr: null,
          ssim: null,
          epi: 0.96,
          edgeMetricLabel: "Touzi EPI",
          gradRatioLegacy: 0.51,
          radBias: 0.9273,
          ratioMean: 0.9905,
          ratioEnl: 9.1,
          ratioGradCorr: 0.01,
          gitCommit: "abc",
          config: {},
          rois: {
            water_garda_north: {
              ENL_noisy: 7.82,
              ENL_despeckled: 526.0,
              RadiometricBias: 1.0369,
              EPI: 0.053,
              ratio_mean: 0.96,
              ratio_ENL: 8.6,
            },
            mean_water: {
              ENL_noisy: 7.69,
              ENL_despeckled: 449.0,
              RadiometricBias: 1.0188,
              EPI: 0.057,
              ratio_mean: 0.9769,
              ratio_ENL: 8.61,
            },
          },
        },
      },
    };

    render(<RadiometricBiasScreen runs={RUN_REGISTRY.slice(0, 1)} runStates={states} />);
    expect(screen.getByText(/Ideal target = 1\.0000/i)).toBeInTheDocument();
    expect(screen.getByText("1.0369")).toBeInTheDocument();
  });
});
