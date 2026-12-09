export type ScreenId =
  | "overview"
  | "live"
  | "viewer"
  | "experiments"
  | "training"
  | "bias";

export interface RoiMetrics {
  ENL_noisy: number;
  ENL_despeckled: number;
  RadiometricBias: number;
  Touzi_EPI?: number;
  grad_ratio_legacy?: number;
  EPI?: number;
  ratio_mean: number;
  ratio_enl?: number;
  ratio_ENL?: number;
  ratio_grad_corr?: number;
}

export type RunKind = "real_grd" | "synthetic" | "baseline_grd" | "baseline_slc";

export interface RealGrdResult {
  git_commit: string;
  checkpoint: string;
  config: Record<string, string | number | boolean | null>;
  test_dir: string;
  L: number;
  noisy_L?: number;
  n_patches: number;
  status?: string;
  status_reason?: string | null;
  Touzi_EPI_mean?: number;
  Touzi_EPI_std?: number;
  grad_ratio_legacy?: number;
  EPI_mean?: number;
  EPI_std?: number;
  ratio_mean: number;
  ratio_std: number;
  ratio_enl?: number;
  ratio_ENL_mean?: number;
  ratio_grad_corr_mean?: number;
  RadBias_mean: number | null;
  RadBias_std: number | null;
  rois: Record<string, RoiMetrics>;
}

export interface SyntheticResult {
  git_commit?: string;
  config?: Record<string, string | number | boolean | null>;
  L?: number;
  noisy_L?: number;
  status?: string;
  status_reason?: string | null;
  PSNR_mean: number;
  PSNR_std: number;
  SSIM_mean: number;
  SSIM_std: number;
  ENL_mean: number;
  ENL_std: number;
  grad_corr_mean?: number;
  grad_corr_std?: number;
  ratio_mean?: number;
  ratio_std?: number;
  ratio_enl?: number;
  ratio_grad_corr_mean?: number;
  RadBias_mean: number;
  RadBias_std: number;
  n_patches: number;
}

export interface BaselineResult {
  git_commit: string;
  baseline: string;
  source: string;
  config: Record<string, string | number | boolean | null>;
  n_patches: number;
  noisy_L?: number;
  status?: string;
  status_reason?: string | null;
  Touzi_EPI_mean?: number;
  Touzi_EPI_std?: number;
  grad_ratio_legacy?: number;
  EPI_mean?: number;
  EPI_std?: number;
  ratio_mean: number;
  ratio_std: number;
  ratio_enl?: number;
  ratio_ENL_mean?: number;
  ratio_grad_corr_mean?: number;
  RadBias_mean: number | null;
  RadBias_std: number | null;
  rois: Record<string, RoiMetrics>;
  hom_ENL_noisy?: number;
  hom_ENL_despeckled?: number;
}

export interface RunDescriptor {
  id: string;
  label: string;
  fileName: string;
  kind: RunKind;
  reproduceCmd: string;
}

export interface NormalizedRunSummary {
  id: string;
  label: string;
  kind: RunKind;
  fileName: string;
  runStatus: string;
  statusReason: string | null;
  nPatches: number;
  noisyL: number | null;
  enl: number | null;
  enlLabel: string;
  psnr: number | null;
  ssim: number | null;
  epi: number | null;
  edgeMetricLabel: string;
  gradRatioLegacy: number | null;
  radBias: number | null;
  ratioMean: number | null;
  ratioEnl: number | null;
  ratioGradCorr: number | null;
  gitCommit: string | null;
  config: Record<string, string | number | boolean | null>;
  rois: Record<string, RoiMetrics>;
}

export type LoadState<T> =
  | { status: "loading" }
  | { status: "missing"; command: string; fileName: string }
  | { status: "error"; message: string; fileName: string }
  | { status: "ready"; data: T };

export interface PreviewMethod {
  id: string;
  label: string;
  despeckledUrl: string;
  despeckledStretchedUrl?: string;
  ratioUrl: string;
}

export interface PreviewScene {
  id: string;
  label: string;
  sourcePatch: string;
  sceneId?: string;
  split?: string;
  noisyUrl: string;
  methods: PreviewMethod[];
}

export interface PreviewManifest {
  scenes: PreviewScene[];
}

export interface EpochPoint {
  epoch: number;
  maxEpochs: number;
  trainLoss: number;
  valLoss: number;
  elapsedSec: number;
}

export interface TrainingLogDescriptor {
  id: string;
  label: string;
  fileName: string;
  reproduceCmd: string;
  color: string;
}

export interface TrainingLogRun {
  id: string;
  label: string;
  fileName: string;
  color: string;
  epochs: EpochPoint[];
  bestEpoch: number;
  bestValLoss: number;
}

export interface TrainedModelInfo {
  id: string;
  label: string;
  loss: string;
  L: number;
  whitening: boolean;
  base_channels: number;
  depth: number;
  input_domain: string;
  size_mb: number;
}

export interface SamplePatchInfo {
  name: string;
  label: string;
}

export interface LiveInferenceMetrics {
  ratio_mean: number;
  ratio_std: number;
  ratio_ENL: number;
  EPI: number;
  ENL_noisy: number;
  ENL_despeckled: number;
  PSNR?: number;
  SSIM?: number;
}

export interface LiveInferenceResponse {
  checkpoint: string;
  input_name: string;
  input_format: string;
  input_dtype: string;
  image_shape: [number, number];
  is_radiometrically_valid: boolean;
  L: number;
  input_domain: string;
  whitening_note: string;
  device: string;
  elapsed_ms: number;
  preview_db_range: [number, number];
  metrics: LiveInferenceMetrics;
  noisy_preview_url: string;
  despeckled_preview_url: string;
  ratio_preview_url: string;
  ratio_slider_url?: string;
  despeckled_npy_b64: string;
}
