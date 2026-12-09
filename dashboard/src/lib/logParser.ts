import type {
  EpochPoint,
  LoadState,
  TrainingLogDescriptor,
  TrainingLogRun,
} from "../types/results";

export const LOG_REGISTRY: readonly TrainingLogDescriptor[] = [
  {
    id: "real_a1_gamma_nll",
    label: "Ours A1 — Gamma NLL",
    fileName: "real_a1_gamma_nll.log",
    reproduceCmd:
      "python -u train.py --config configs/real_a1_default.yaml | tee dashboard/public/data/logs/real_a1_gamma_nll.log",
    color: "#3B1C24",
  },
  {
    id: "real_a1_refined",
    label: "Ours A1 Refined — Non-blind Residual",
    fileName: "real_a1_refined.log",
    reproduceCmd:
      "python -u train.py --config configs/real_a1_refined.yaml | tee dashboard/public/data/logs/real_a1_refined.log",
    color: "#047857",
  },
  {
    id: "real_a2_bias_mse",
    label: "Ablation A2 — Bias-Corrected MSE",
    fileName: "real_a2_bias_mse.log",
    reproduceCmd:
      "python -u train.py --config configs/real_a2_bias_mse.yaml | tee dashboard/public/data/logs/real_a2_bias_mse.log",
    color: "#C59B27",
  },
  {
    id: "real_a3_no_whitening",
    label: "Ablation A3 — No Whitening Flag",
    fileName: "real_a3_no_whitening.log",
    reproduceCmd:
      "python -u train.py --config configs/real_a3_no_whitening.yaml | tee dashboard/public/data/logs/real_a3_no_whitening.log",
    color: "#0F766E",
  },
  {
    id: "real_a4_standard_mse",
    label: "Ablation A4 — Standard N2N MSE",
    fileName: "real_a4_standard_mse.log",
    reproduceCmd:
      "python -u train.py --config configs/real_a4_standard_mse.yaml | tee dashboard/public/data/logs/real_a4_standard_mse.log",
    color: "#991B1B",
  },
];

const EPOCH_RE =
  /Epoch\s+(\d+)\/(\d+)\s+\|\s+train=([-+]?\d+(?:\.\d+)?)\s+\|\s+val=([-+]?\d+(?:\.\d+)?)\s+\|\s+([-+]?\d+(?:\.\d+)?)s/;

export function parseTrainingLog(
  rawText: string,
  descriptor: TrainingLogDescriptor
): TrainingLogRun {
  const epochs: EpochPoint[] = [];
  for (const line of rawText.split(/\r?\n/)) {
    const match = EPOCH_RE.exec(line);
    if (!match) continue;
    const epoch = Number(match[1]);
    const maxEpochs = Number(match[2]);
    const trainLoss = Number(match[3]);
    const valLoss = Number(match[4]);
    const elapsedSec = Number(match[5]);
    if (
      Number.isFinite(epoch) &&
      Number.isFinite(maxEpochs) &&
      Number.isFinite(trainLoss) &&
      Number.isFinite(valLoss) &&
      Number.isFinite(elapsedSec)
    ) {
      epochs.push({ epoch, maxEpochs, trainLoss, valLoss, elapsedSec });
    }
  }

  if (epochs.length === 0) {
    throw new Error(
      `Malformed ${descriptor.fileName}: no "Epoch N/M | train=... | val=..." lines found.`
    );
  }

  let bestEpoch = epochs[0]!.epoch;
  let bestValLoss = epochs[0]!.valLoss;
  for (const pt of epochs) {
    if (pt.valLoss < bestValLoss) {
      bestValLoss = pt.valLoss;
      bestEpoch = pt.epoch;
    }
  }

  return {
    id: descriptor.id,
    label: descriptor.label,
    fileName: descriptor.fileName,
    color: descriptor.color,
    epochs,
    bestEpoch,
    bestValLoss,
  };
}

export async function loadTrainingLog(
  descriptor: TrainingLogDescriptor,
  fetcher: typeof fetch = fetch
): Promise<LoadState<TrainingLogRun>> {
  try {
    const response = await fetcher(`/data/logs/${descriptor.fileName}`);
    if (response.status === 404) {
      return {
        status: "missing",
        command: descriptor.reproduceCmd,
        fileName: descriptor.fileName,
      };
    }
    if (!response.ok) {
      return {
        status: "error",
        message: `HTTP ${response.status} loading logs/${descriptor.fileName}`,
        fileName: descriptor.fileName,
      };
    }
    const text = await response.text();
    // Vite SPA fallback returns index.html on missing static file in some modes
    if (text.trimStart().startsWith("<!doctype html") || text.trimStart().startsWith("<html")) {
      return {
        status: "missing",
        command: descriptor.reproduceCmd,
        fileName: descriptor.fileName,
      };
    }
    const parsed = parseTrainingLog(text, descriptor);
    return { status: "ready", data: parsed };
  } catch (err) {
    const msg = err instanceof Error ? err.message : "Unknown error parsing training log";
    return { status: "error", message: msg, fileName: descriptor.fileName };
  }
}
