import type {
  BaselineResult,
  LoadState,
  NormalizedRunSummary,
  PreviewManifest,
  PreviewMethod,
  PreviewScene,
  RealGrdResult,
  RoiMetrics,
  RunDescriptor,
  SyntheticResult,
} from "../types/results";

export const RUN_REGISTRY: readonly RunDescriptor[] = [
  {
    id: "real_a1_gamma_nll",
    label: "Ours A1 — Gamma NLL (Real GRD)",
    fileName: "real_a1_gamma_nll.json",
    kind: "real_grd",
    reproduceCmd:
      "python evaluate.py --checkpoint checkpoints/real_s1/real_a1_gamma_nll/best.pt --test-dir data/processed/patches_real_grd/test --test-index data/processed/patches_real_grd/test_patch_index.json --roi-geojson experiments/real_s1/rois.geojson --L 5 --output results/real_a1_gamma_nll.json",
  },
  {
    id: "real_a1_refined",
    label: "Ours A1 Refined — Non-blind Residual (Real GRD)",
    fileName: "real_a1_refined.json",
    kind: "real_grd",
    reproduceCmd:
      "python evaluate.py --checkpoint checkpoints/real_s1/real_a1_refined/best.pt --test-dir data/processed/patches_real_grd/test --test-index data/processed/patches_real_grd/test_patch_index.json --roi-geojson experiments/real_s1/rois.geojson --L 5 --output results/real_a1_refined.json",
  },
  {
    id: "real_a2_bias_mse",
    label: "Ablation A2 — Bias-Corrected MSE (Real GRD)",
    fileName: "real_a2_bias_mse.json",
    kind: "real_grd",
    reproduceCmd:
      "python evaluate.py --checkpoint checkpoints/real_s1/real_a2_bias_mse/best.pt --test-dir data/processed/patches_real_grd/test --test-index data/processed/patches_real_grd/test_patch_index.json --roi-geojson experiments/real_s1/rois.geojson --L 5 --output results/real_a2_bias_mse.json",
  },
  {
    id: "real_a3_no_whitening",
    label: "Ablation A3 — No Whitening Flag (Real GRD)",
    fileName: "real_a3_no_whitening.json",
    kind: "real_grd",
    reproduceCmd:
      "python evaluate.py --checkpoint checkpoints/real_s1/real_a3_no_whitening/best.pt --test-dir data/processed/patches_real_grd/test --test-index data/processed/patches_real_grd/test_patch_index.json --roi-geojson experiments/real_s1/rois.geojson --L 5 --output results/real_a3_no_whitening.json",
  },
  {
    id: "real_a4_standard_mse",
    label: "Ablation A4 — Standard N2N MSE (Real GRD)",
    fileName: "real_a4_standard_mse.json",
    kind: "real_grd",
    reproduceCmd:
      "python evaluate.py --checkpoint checkpoints/real_s1/real_a4_standard_mse/best.pt --test-dir data/processed/patches_real_grd/test --test-index data/processed/patches_real_grd/test_patch_index.json --roi-geojson experiments/real_s1/rois.geojson --L 5 --output results/real_a4_standard_mse.json",
  },
  {
    id: "baseline_sar2sar",
    label: "Baseline — SAR2SAR (Real GRD)",
    fileName: "baseline_sar2sar.json",
    kind: "baseline_grd",
    reproduceCmd: "python scripts/run_baselines.py",
  },
  {
    id: "baseline_sar_cnn",
    label: "Baseline — SAR-CNN (Real GRD)",
    fileName: "baseline_sar_cnn.json",
    kind: "baseline_grd",
    reproduceCmd: "python scripts/run_baselines.py",
  },
  {
    id: "baseline_merlin_slc",
    label: "Baseline — MERLIN Sentinel-TOPS (Real SLC)",
    fileName: "baseline_merlin_slc.json",
    kind: "baseline_slc",
    reproduceCmd: "python scripts/run_baselines.py",
  },
  {
    id: "gamma_nll_L1",
    label: "Synthetic A1 — Gamma NLL (L=1)",
    fileName: "gamma_nll_L1.json",
    kind: "synthetic",
    reproduceCmd:
      "python evaluate.py --checkpoint checkpoints/gamma_nll__L1__ws1__seed42/best.pt --clean-dir data/processed/patches/clean_test --L 1 --output results/gamma_nll_L1.json",
  },
  {
    id: "synth_a2_bias_mse",
    label: "Synthetic A2 — Bias-Corrected MSE (L=1)",
    fileName: "synth_a2_bias_mse.json",
    kind: "synthetic",
    reproduceCmd:
      "python evaluate.py --checkpoint checkpoints/ablation_a2_bias_mse/best.pt --clean-dir data/processed/patches/clean_test --L 1 --output results/synth_a2_bias_mse.json",
  },
  {
    id: "synth_a3_no_whitening",
    label: "Synthetic A3 — No Whitening (L=1)",
    fileName: "synth_a3_no_whitening.json",
    kind: "synthetic",
    reproduceCmd:
      "python evaluate.py --checkpoint checkpoints/ablation_a3_no_whitening/best.pt --clean-dir data/processed/patches/clean_test --L 1 --output results/synth_a3_no_whitening.json",
  },
  {
    id: "synth_a4_standard_mse",
    label: "Synthetic A4 — Standard MSE (L=1)",
    fileName: "synth_a4_standard_mse.json",
    kind: "synthetic",
    reproduceCmd:
      "python evaluate.py --checkpoint checkpoints/ablation_a4_standard_mse/best.pt --clean-dir data/processed/patches/clean_test --L 1 --output results/synth_a4_standard_mse.json",
  },
  {
    id: "synth_sar_cnn_L1",
    label: "Synthetic Baseline — SAR-CNN (L=1)",
    fileName: "synth_sar_cnn_L1.json",
    kind: "synthetic",
    reproduceCmd: "python scripts/eval_synth_baselines.py",
  },
  {
    id: "synth_sar2sar_L1",
    label: "Synthetic Baseline — SAR2SAR (L=1)",
    fileName: "synth_sar2sar_L1.json",
    kind: "synthetic",
    reproduceCmd: "python scripts/eval_synth_baselines.py",
  },
];

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function assertRois(raw: unknown, fileName: string): Record<string, RoiMetrics> {
  if (!isRecord(raw)) {
    throw new Error(`Malformed ${fileName}: "rois" must be an object.`);
  }
  const out: Record<string, RoiMetrics> = {};
  for (const [key, val] of Object.entries(raw)) {
    if (!isRecord(val)) {
      throw new Error(`Malformed ${fileName}: ROI "${key}" must be an object.`);
    }
    const ratioEnlVal = isFiniteNumber(val["ratio_enl"])
      ? (val["ratio_enl"] as number)
      : isFiniteNumber(val["ratio_ENL"])
        ? (val["ratio_ENL"] as number)
        : NaN;
    const touziVal = isFiniteNumber(val["Touzi_EPI"])
      ? (val["Touzi_EPI"] as number)
      : isFiniteNumber(val["EPI"])
        ? (val["EPI"] as number)
        : NaN;
    if (
      !isFiniteNumber(val["ENL_noisy"]) ||
      !isFiniteNumber(val["ENL_despeckled"]) ||
      !isFiniteNumber(val["RadiometricBias"]) ||
      !isFiniteNumber(val["ratio_mean"]) ||
      !Number.isFinite(ratioEnlVal) ||
      !Number.isFinite(touziVal)
    ) {
      throw new Error(`Malformed ${fileName}: ROI "${key}" has invalid or missing numeric fields.`);
    }
    out[key] = {
      ENL_noisy: val["ENL_noisy"] as number,
      ENL_despeckled: val["ENL_despeckled"] as number,
      RadiometricBias: val["RadiometricBias"] as number,
      Touzi_EPI: touziVal,
      grad_ratio_legacy: isFiniteNumber(val["grad_ratio_legacy"])
        ? (val["grad_ratio_legacy"] as number)
        : undefined,
      EPI: isFiniteNumber(val["EPI"]) ? (val["EPI"] as number) : undefined,
      ratio_mean: val["ratio_mean"] as number,
      ratio_enl: ratioEnlVal,
      ratio_ENL: ratioEnlVal,
      ratio_grad_corr: isFiniteNumber(val["ratio_grad_corr"])
        ? (val["ratio_grad_corr"] as number)
        : undefined,
    };
  }
  return out;
}

function assertConfigMap(
  raw: unknown,
  fileName: string
): Record<string, string | number | boolean | null> {
  if (!isRecord(raw)) {
    throw new Error(`Malformed ${fileName}: "config" must be an object.`);
  }
  const out: Record<string, string | number | boolean | null> = {};
  for (const [k, v] of Object.entries(raw)) {
    if (
      v === null ||
      typeof v === "string" ||
      typeof v === "number" ||
      typeof v === "boolean"
    ) {
      out[k] = v;
    } else {
      throw new Error(`Malformed ${fileName}: "config.${k}" must be a primitive value.`);
    }
  }
  return out;
}

export function validateRealGrdResult(raw: unknown, fileName: string): RealGrdResult {
  if (!isRecord(raw)) throw new Error(`Malformed ${fileName}: expected JSON object.`);
  if (typeof raw["git_commit"] !== "string" || !raw["git_commit"]) {
    throw new Error(`Malformed ${fileName}: missing "git_commit".`);
  }
  if (typeof raw["checkpoint"] !== "string") {
    throw new Error(`Malformed ${fileName}: missing "checkpoint".`);
  }
  const edgeVal = isFiniteNumber(raw["Touzi_EPI_mean"])
    ? raw["Touzi_EPI_mean"]
    : isFiniteNumber(raw["EPI_mean"])
      ? raw["EPI_mean"]
      : null;
  if (!isFiniteNumber(raw["n_patches"]) || edgeVal === null) {
    throw new Error(`Malformed ${fileName}: missing required numeric evaluation fields.`);
  }
  const ratioEnl = isFiniteNumber(raw["ratio_enl"])
    ? raw["ratio_enl"]
    : isFiniteNumber(raw["ratio_ENL_mean"])
      ? raw["ratio_ENL_mean"]
      : 0;
  return {
    git_commit: raw["git_commit"],
    checkpoint: raw["checkpoint"],
    config: assertConfigMap(raw["config"], fileName),
    test_dir: typeof raw["test_dir"] === "string" ? raw["test_dir"] : "",
    L: isFiniteNumber(raw["L"]) ? raw["L"] : 5,
    noisy_L: isFiniteNumber(raw["noisy_L"]) ? raw["noisy_L"] : undefined,
    n_patches: raw["n_patches"],
    status: typeof raw["status"] === "string" ? raw["status"] : "ok",
    status_reason: typeof raw["status_reason"] === "string" ? raw["status_reason"] : null,
    Touzi_EPI_mean: isFiniteNumber(raw["Touzi_EPI_mean"]) ? raw["Touzi_EPI_mean"] : edgeVal,
    Touzi_EPI_std: isFiniteNumber(raw["Touzi_EPI_std"]) ? raw["Touzi_EPI_std"] : 0,
    grad_ratio_legacy: isFiniteNumber(raw["grad_ratio_legacy"]) ? raw["grad_ratio_legacy"] : undefined,
    EPI_mean: isFiniteNumber(raw["EPI_mean"]) ? raw["EPI_mean"] : undefined,
    EPI_std: isFiniteNumber(raw["EPI_std"]) ? raw["EPI_std"] : 0,
    ratio_mean: isFiniteNumber(raw["ratio_mean"]) ? raw["ratio_mean"] : 0,
    ratio_std: isFiniteNumber(raw["ratio_std"]) ? raw["ratio_std"] : 0,
    ratio_enl: ratioEnl,
    ratio_ENL_mean: ratioEnl,
    ratio_grad_corr_mean: isFiniteNumber(raw["ratio_grad_corr_mean"]) ? raw["ratio_grad_corr_mean"] : undefined,
    RadBias_mean: isFiniteNumber(raw["RadBias_mean"]) ? raw["RadBias_mean"] : null,
    RadBias_std: isFiniteNumber(raw["RadBias_std"]) ? raw["RadBias_std"] : 0,
    rois: assertRois(raw["rois"], fileName),
  };
}

export function validateBaselineResult(raw: unknown, fileName: string): BaselineResult {
  if (!isRecord(raw)) throw new Error(`Malformed ${fileName}: expected JSON object.`);
  if (typeof raw["git_commit"] !== "string" || typeof raw["baseline"] !== "string") {
    throw new Error(`Malformed ${fileName}: missing "git_commit" or "baseline".`);
  }
  const edgeVal = isFiniteNumber(raw["Touzi_EPI_mean"])
    ? raw["Touzi_EPI_mean"]
    : isFiniteNumber(raw["EPI_mean"])
      ? raw["EPI_mean"]
      : null;
  if (!isFiniteNumber(raw["n_patches"]) || edgeVal === null) {
    throw new Error(`Malformed ${fileName}: missing required numeric evaluation fields.`);
  }
  const ratioEnl = isFiniteNumber(raw["ratio_enl"])
    ? raw["ratio_enl"]
    : isFiniteNumber(raw["ratio_ENL_mean"])
      ? raw["ratio_ENL_mean"]
      : 0;
  return {
    git_commit: raw["git_commit"],
    baseline: raw["baseline"],
    source: typeof raw["source"] === "string" ? raw["source"] : "",
    config: assertConfigMap(raw["config"], fileName),
    n_patches: raw["n_patches"],
    noisy_L: isFiniteNumber(raw["noisy_L"]) ? raw["noisy_L"] : undefined,
    status: typeof raw["status"] === "string" ? raw["status"] : "ok",
    status_reason: typeof raw["status_reason"] === "string" ? raw["status_reason"] : null,
    Touzi_EPI_mean: isFiniteNumber(raw["Touzi_EPI_mean"]) ? raw["Touzi_EPI_mean"] : edgeVal,
    Touzi_EPI_std: isFiniteNumber(raw["Touzi_EPI_std"]) ? raw["Touzi_EPI_std"] : 0,
    grad_ratio_legacy: isFiniteNumber(raw["grad_ratio_legacy"]) ? raw["grad_ratio_legacy"] : undefined,
    EPI_mean: isFiniteNumber(raw["EPI_mean"]) ? raw["EPI_mean"] : undefined,
    EPI_std: isFiniteNumber(raw["EPI_std"]) ? raw["EPI_std"] : 0,
    ratio_mean: isFiniteNumber(raw["ratio_mean"]) ? raw["ratio_mean"] : 0,
    ratio_std: isFiniteNumber(raw["ratio_std"]) ? raw["ratio_std"] : 0,
    ratio_enl: ratioEnl,
    ratio_ENL_mean: ratioEnl,
    ratio_grad_corr_mean: isFiniteNumber(raw["ratio_grad_corr_mean"]) ? raw["ratio_grad_corr_mean"] : undefined,
    RadBias_mean: isFiniteNumber(raw["RadBias_mean"]) ? raw["RadBias_mean"] : null,
    RadBias_std: isFiniteNumber(raw["RadBias_std"]) ? raw["RadBias_std"] : 0,
    rois: assertRois(raw["rois"], fileName),
    hom_ENL_noisy: isFiniteNumber(raw["hom_ENL_noisy"]) ? raw["hom_ENL_noisy"] : undefined,
    hom_ENL_despeckled: isFiniteNumber(raw["hom_ENL_despeckled"]) ? raw["hom_ENL_despeckled"] : undefined,
  };
}

export function validateSyntheticResult(raw: unknown, fileName: string): SyntheticResult {
  if (!isRecord(raw)) throw new Error(`Malformed ${fileName}: expected JSON object.`);
  const required = ["PSNR_mean", "SSIM_mean", "ENL_mean", "RadBias_mean", "n_patches"] as const;
  for (const key of required) {
    if (!isFiniteNumber(raw[key])) {
      throw new Error(`Malformed ${fileName}: missing numeric field "${key}".`);
    }
  }
  return {
    git_commit: typeof raw["git_commit"] === "string" ? raw["git_commit"] : undefined,
    config: isRecord(raw["config"]) ? assertConfigMap(raw["config"], fileName) : undefined,
    L: isFiniteNumber(raw["L"]) ? raw["L"] : 1,
    noisy_L: isFiniteNumber(raw["noisy_L"]) ? raw["noisy_L"] : 1,
    status: typeof raw["status"] === "string" ? raw["status"] : "ok",
    status_reason: typeof raw["status_reason"] === "string" ? raw["status_reason"] : null,
    PSNR_mean: raw["PSNR_mean"] as number,
    PSNR_std: isFiniteNumber(raw["PSNR_std"]) ? raw["PSNR_std"] : 0,
    SSIM_mean: raw["SSIM_mean"] as number,
    SSIM_std: isFiniteNumber(raw["SSIM_std"]) ? raw["SSIM_std"] : 0,
    ENL_mean: raw["ENL_mean"] as number,
    ENL_std: isFiniteNumber(raw["ENL_std"]) ? raw["ENL_std"] : 0,
    grad_corr_mean: isFiniteNumber(raw["grad_corr_mean"]) ? raw["grad_corr_mean"] : undefined,
    grad_corr_std: isFiniteNumber(raw["grad_corr_std"]) ? raw["grad_corr_std"] : undefined,
    ratio_mean: isFiniteNumber(raw["ratio_mean"]) ? raw["ratio_mean"] : undefined,
    ratio_std: isFiniteNumber(raw["ratio_std"]) ? raw["ratio_std"] : undefined,
    ratio_enl: isFiniteNumber(raw["ratio_enl"]) ? raw["ratio_enl"] : undefined,
    ratio_grad_corr_mean: isFiniteNumber(raw["ratio_grad_corr_mean"]) ? raw["ratio_grad_corr_mean"] : undefined,
    RadBias_mean: raw["RadBias_mean"] as number,
    RadBias_std: isFiniteNumber(raw["RadBias_std"]) ? raw["RadBias_std"] : 0,
    n_patches: raw["n_patches"] as number,
  };
}

export function normalizeRun(descriptor: RunDescriptor, raw: unknown): NormalizedRunSummary {
  if (descriptor.kind === "synthetic") {
    const d = validateSyntheticResult(raw, descriptor.fileName);
    return {
      id: descriptor.id,
      label: descriptor.label,
      kind: descriptor.kind,
      fileName: descriptor.fileName,
      runStatus: d.status ?? "ok",
      statusReason: d.status_reason ?? null,
      nPatches: d.n_patches,
      noisyL: d.noisy_L ?? d.L ?? 1,
      enl: d.ENL_mean,
      enlLabel: "ENL (mean across patches)",
      psnr: d.PSNR_mean,
      ssim: d.SSIM_mean,
      epi: d.grad_corr_mean ?? null,
      edgeMetricLabel: "Gradient Corr",
      gradRatioLegacy: null,
      radBias: d.RadBias_mean,
      ratioMean: d.ratio_mean ?? null,
      ratioEnl: d.ratio_enl ?? null,
      ratioGradCorr: d.ratio_grad_corr_mean ?? null,
      gitCommit: d.git_commit ?? null,
      config: d.config ?? {},
      rois: {},
    };
  }

  if (descriptor.kind === "real_grd") {
    const d = validateRealGrdResult(raw, descriptor.fileName);
    const waterEnl = d.rois["mean_water"]?.ENL_despeckled ?? null;
    return {
      id: descriptor.id,
      label: descriptor.label,
      kind: descriptor.kind,
      fileName: descriptor.fileName,
      runStatus: d.status ?? "ok",
      statusReason: d.status_reason ?? null,
      nPatches: d.n_patches,
      noisyL: d.noisy_L ?? d.L ?? 5,
      enl: waterEnl,
      enlLabel: "Water ROI ENL",
      psnr: null,
      ssim: null,
      epi: d.Touzi_EPI_mean ?? d.EPI_mean ?? null,
      edgeMetricLabel: "Touzi EPI",
      gradRatioLegacy: d.grad_ratio_legacy ?? null,
      radBias: d.RadBias_mean,
      ratioMean: d.ratio_mean,
      ratioEnl: d.ratio_enl ?? d.ratio_ENL_mean ?? null,
      ratioGradCorr: d.ratio_grad_corr_mean ?? null,
      gitCommit: d.git_commit,
      config: d.config,
      rois: d.rois,
    };
  }

  const d = validateBaselineResult(raw, descriptor.fileName);
  const enlVal =
    descriptor.kind === "baseline_slc"
      ? (d.hom_ENL_despeckled ?? null)
      : (d.rois["mean_water"]?.ENL_despeckled ?? null);
  return {
    id: descriptor.id,
    label: descriptor.label,
    kind: descriptor.kind,
    fileName: descriptor.fileName,
    runStatus: d.status ?? "ok",
    statusReason: d.status_reason ?? null,
    nPatches: d.n_patches,
    noisyL: d.noisy_L ?? (descriptor.kind === "baseline_slc" ? 1 : 5),
    enl: enlVal,
    enlLabel: descriptor.kind === "baseline_slc" ? "Homogeneous SLC ENL" : "Water ROI ENL",
    psnr: null,
    ssim: null,
    epi: d.Touzi_EPI_mean ?? d.EPI_mean ?? null,
    edgeMetricLabel: "Touzi EPI",
    gradRatioLegacy: d.grad_ratio_legacy ?? null,
    radBias: d.RadBias_mean,
    ratioMean: d.ratio_mean,
    ratioEnl: d.ratio_enl ?? d.ratio_ENL_mean ?? null,
    ratioGradCorr: d.ratio_grad_corr_mean ?? null,
    gitCommit: d.git_commit,
    config: { source: d.source, ...d.config },
    rois: d.rois,
  };
}

export async function loadRunResult(
  descriptor: RunDescriptor,
  fetcher: typeof fetch = fetch
): Promise<LoadState<NormalizedRunSummary>> {
  try {
    const response = await fetcher(`/data/results/${descriptor.fileName}`);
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
        message: `HTTP ${response.status} loading results/${descriptor.fileName}`,
        fileName: descriptor.fileName,
      };
    }
    let parsed: unknown;
    try {
      parsed = await response.json();
    } catch {
      return {
        status: "error",
        message: `Malformed JSON in results/${descriptor.fileName}: invalid JSON syntax.`,
        fileName: descriptor.fileName,
      };
    }
    const normalized = normalizeRun(descriptor, parsed);
    return { status: "ready", data: normalized };
  } catch (err) {
    const msg = err instanceof Error ? err.message : "Unknown validation error";
    return {
      status: "error",
      message: msg,
      fileName: descriptor.fileName,
    };
  }
}

export function validatePreviewManifest(raw: unknown): PreviewManifest {
  if (!isRecord(raw) || !Array.isArray(raw["scenes"])) {
    throw new Error('Malformed previews/manifest.json: expected { "scenes": [...] }.');
  }
  const scenes: PreviewScene[] = raw["scenes"].map((s, idx) => {
    if (!isRecord(s)) {
      throw new Error(`Malformed previews/manifest.json: scene[${idx}] must be an object.`);
    }
    if (
      typeof s["id"] !== "string" ||
      typeof s["label"] !== "string" ||
      typeof s["sourcePatch"] !== "string" ||
      typeof s["noisyUrl"] !== "string" ||
      !Array.isArray(s["methods"])
    ) {
      throw new Error(`Malformed previews/manifest.json: scene[${idx}] missing required fields.`);
    }
    const methods: PreviewMethod[] = s["methods"].map((m, mIdx) => {
      if (
        !isRecord(m) ||
        typeof m["id"] !== "string" ||
        typeof m["label"] !== "string" ||
        typeof m["despeckledUrl"] !== "string" ||
        typeof m["ratioUrl"] !== "string"
      ) {
        throw new Error(
          `Malformed previews/manifest.json: scene[${idx}].methods[${mIdx}] invalid.`
        );
      }
      return {
        id: m["id"],
        label: m["label"],
        despeckledUrl: m["despeckledUrl"],
        despeckledStretchedUrl:
          typeof m["despeckledStretchedUrl"] === "string"
            ? m["despeckledStretchedUrl"]
            : undefined,
        ratioUrl: m["ratioUrl"],
      };
    });
    return {
      id: s["id"],
      label: s["label"],
      sourcePatch: s["sourcePatch"],
      sceneId: typeof s["sceneId"] === "string" ? s["sceneId"] : undefined,
      split: typeof s["split"] === "string" ? s["split"] : undefined,
      noisyUrl: s["noisyUrl"],
      methods,
    };
  });
  return { scenes };
}

export async function loadPreviewManifest(
  fetcher: typeof fetch = fetch
): Promise<LoadState<PreviewManifest>> {
  const fileName = "previews/manifest.json";
  const command = "python scripts/export_previews.py --test-dir data/processed/patches_real_grd/test";
  try {
    const response = await fetcher(`/data/${fileName}`);
    if (response.status === 404) {
      return { status: "missing", command, fileName };
    }
    if (!response.ok) {
      return { status: "error", message: `HTTP ${response.status} loading ${fileName}`, fileName };
    }
    let parsed: unknown;
    try {
      parsed = await response.json();
    } catch {
      return { status: "error", message: `Malformed JSON in ${fileName}.`, fileName };
    }
    const manifest = validatePreviewManifest(parsed);
    if (manifest.scenes.length === 0) {
      return { status: "missing", command, fileName };
    }
    return { status: "ready", data: manifest };
  } catch (err) {
    const msg = err instanceof Error ? err.message : "Unknown error loading previews";
    return { status: "error", message: msg, fileName };
  }
}
