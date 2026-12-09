import {
  useEffect,
  useId,
  useRef,
  useState,
  type DragEvent,
  type KeyboardEvent,
  type PointerEvent,
} from "react";
import { SAR_COLORMAPS, type ColormapId } from "../../lib/colormaps";
import type {
  LiveInferenceResponse,
  SamplePatchInfo,
  TrainedModelInfo,
} from "../../types/results";
import { Badge } from "../ui/Badge";
import { Button } from "../ui/Button";
import { EmptyState } from "../ui/EmptyState";
import { SectionHeader } from "../ui/SectionHeader";

interface LiveInferenceScreenProps {
  className?: string;
}

const ACCEPTED_EXTENSIONS = [".npy", ".tif", ".tiff", ".png", ".jpg", ".jpeg"];

function clampSplit(val: number): number {
  return Math.max(0, Math.min(100, Math.round(val)));
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function downloadDataUrl(url: string, filename: string): void {
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
}

function downloadBase64Bytes(b64: string, filename: string): void {
  const raw = atob(b64);
  const bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) {
    bytes[i] = raw.charCodeAt(i);
  }
  const blob = new Blob([bytes], { type: "application/octet-stream" });
  const url = URL.createObjectURL(blob);
  downloadDataUrl(url, filename);
  URL.revokeObjectURL(url);
}

export function LiveInferenceScreen({ className = "" }: LiveInferenceScreenProps) {
  const [models, setModels] = useState<TrainedModelInfo[]>([]);
  const [samples, setSamples] = useState<SamplePatchInfo[]>([]);
  const [modelsStatus, setModelsStatus] = useState<"loading" | "ready" | "error">("loading");
  const [modelsError, setModelsError] = useState<string>("");

  const [selectedCheckpoint, setSelectedCheckpoint] = useState<string>("");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [addSyntheticSpeckle, setAddSyntheticSpeckle] = useState<boolean>(false);
  const [isDragOver, setIsDragOver] = useState<boolean>(false);
  const [running, setRunning] = useState<boolean>(false);
  const [inferError, setInferError] = useState<string>("");
  const [result, setResult] = useState<LiveInferenceResponse | null>(null);

  const [viewMode, setViewMode] = useState<"slider" | "triptych">("slider");
  const [showRatio, setShowRatio] = useState<boolean>(false);
  const [colormap, setColormap] = useState<ColormapId>("grayscale");
  const [splitPct, setSplitPct] = useState<number>(50);
  const [dragging, setDragging] = useState<boolean>(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const clipId = useId();
  const filterId = useId();

  useEffect(() => {
    let cancelled = false;
    async function loadModels() {
      try {
        const res = await fetch("/api/models");
        if (!res.ok) {
          throw new Error(`HTTP ${res.status}`);
        }
        const data = (await res.json()) as {
          models: TrainedModelInfo[];
          samples: SamplePatchInfo[];
        };
        if (!cancelled) {
          setModels(data.models ?? []);
          setSamples(data.samples ?? []);
          if (data.models?.[0]) {
            setSelectedCheckpoint(data.models[0].id);
          }
          setModelsStatus("ready");
        }
      } catch (err) {
        if (!cancelled) {
          setModelsStatus("error");
          setModelsError(
            err instanceof Error ? err.message : "Could not connect to inference backend."
          );
        }
      }
    }
    void loadModels();
    return () => {
      cancelled = true;
    };
  }, []);

  function acceptFile(file: File | null) {
    if (!file) return;
    const lower = file.name.toLowerCase();
    const ok = ACCEPTED_EXTENSIONS.some((ext) => lower.endsWith(ext));
    if (!ok) {
      setInferError(
        `Unsupported file '${file.name}'. Please drop a .npy, .tif/.tiff, .png, or .jpg/.jpeg image.`
      );
      return;
    }
    setInferError("");
    setSelectedFile(file);
  }

  function handleDragOver(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    e.stopPropagation();
    if (!isDragOver) setIsDragOver(true);
  }

  function handleDragLeave(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    e.stopPropagation();
    setIsDragOver(false);
  }

  function handleDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    e.stopPropagation();
    setIsDragOver(false);
    const dropped = e.dataTransfer?.files?.[0] ?? null;
    acceptFile(dropped);
  }

  async function runOnUploadedFile() {
    if (!selectedFile || !selectedCheckpoint) return;
    setRunning(true);
    setInferError("");
    try {
      const form = new FormData();
      form.append("file", selectedFile);
      form.append("checkpoint", selectedCheckpoint);
      form.append("tile_size", "256");
      form.append("overlap", "32");
      form.append("add_synthetic_speckle", String(addSyntheticSpeckle));

      const res = await fetch("/api/infer", {
        method: "POST",
        body: form,
      });
      const payload = (await res.json()) as LiveInferenceResponse | { detail?: string };
      if (!res.ok) {
        const msg = "detail" in payload && payload.detail ? payload.detail : `HTTP ${res.status}`;
        throw new Error(msg);
      }
      setResult(payload as LiveInferenceResponse);
      setShowRatio(false);
    } catch (err) {
      setInferError(err instanceof Error ? err.message : "Inference failed.");
    } finally {
      setRunning(false);
    }
  }

  async function runOnSample(sampleName: string) {
    if (!selectedCheckpoint) return;
    setRunning(true);
    setInferError("");
    try {
      const res = await fetch("/api/infer-sample", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sample_name: sampleName,
          checkpoint: selectedCheckpoint,
          tile_size: 256,
          overlap: 32,
          seed: 42,
        }),
      });
      const payload = (await res.json()) as LiveInferenceResponse | { detail?: string };
      if (!res.ok) {
        const msg = "detail" in payload && payload.detail ? payload.detail : `HTTP ${res.status}`;
        throw new Error(msg);
      }
      setResult(payload as LiveInferenceResponse);
      setShowRatio(false);
    } catch (err) {
      setInferError(err instanceof Error ? err.message : "Sample inference failed.");
    } finally {
      setRunning(false);
    }
  }

  function updateFromPointer(e: PointerEvent<HTMLDivElement>) {
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0) return;
    setSplitPct(clampSplit(((e.clientX - rect.left) / rect.width) * 100));
  }

  function handleSliderKeyDown(e: KeyboardEvent<HTMLDivElement>) {
    const step = e.shiftKey ? 1 : 5;
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      setSplitPct((v) => clampSplit(v - step));
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      setSplitPct((v) => clampSplit(v + step));
    } else if (e.key === "Home") {
      e.preventDefault();
      setSplitPct(0);
    } else if (e.key === "End") {
      e.preventDefault();
      setSplitPct(100);
    }
  }

  const activeModel = models.find((m) => m.id === selectedCheckpoint);
  const isNpySelected = selectedFile?.name.toLowerCase().endsWith(".npy") ?? false;
  const imgW = result?.image_shape[1] ?? 256;
  const imgH = result?.image_shape[0] ?? 256;
  const splitX = (splitPct / 100) * imgW;

  return (
    <section id="panel-live" aria-label="Live inference" className={className}>
      <SectionHeader
        title="Live SAR despeckling (drag & drop)"
        description="Drop a SAR patch (.npy, .tif/.tiff GeoTIFF, or .png/.jpg) and run your trained PyTorch SARDespeckleUNet checkpoint in real time."
        actions={
          activeModel ? (
            <div className="checkbox-row">
              <Badge variant="burgundy">{`L=${activeModel.L}`}</Badge>
              <Badge variant="accent">{`${activeModel.size_mb} MB`}</Badge>
            </div>
          ) : null
        }
      />

      {modelsStatus === "error" && (
        <EmptyState
          kind="missing"
          title="Inference API server is not running"
          message={`Could not reach /api/models (${modelsError}). Start the Python FastAPI server in a terminal to enable live drag-and-drop inference:`}
          command="python scripts/serve_inference.py"
        />
      )}

      <div className="live-grid">
        <div className="live-panel">
          <div className="control-group">
            <label htmlFor="live-model-select" className="control-label">
              Trained checkpoint
            </label>
            <select
              id="live-model-select"
              className="select-input"
              value={selectedCheckpoint}
              onChange={(e) => setSelectedCheckpoint(e.target.value)}
              disabled={modelsStatus !== "ready" || running}
            >
              {models.length === 0 ? (
                <option value="">
                  {modelsStatus === "loading" ? "Loading checkpoints..." : "No checkpoints found"}
                </option>
              ) : (
                models.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))
              )}
            </select>
          </div>

          <div
            className={`dropzone ${isDragOver ? "dropzone--active" : ""}`}
            role="button"
            tabIndex={0}
            aria-label="Drag and drop input SAR image here or click to browse"
            onDragEnter={handleDragOver}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            onClick={() => fileInputRef.current?.click()}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                fileInputRef.current?.click();
              }
            }}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".npy,.tif,.tiff,.png,.jpg,.jpeg"
              className="sr-only-input"
              aria-label="Select SAR image file"
              onChange={(e) => acceptFile(e.target.files?.[0] ?? null)}
            />
            <div className="dropzone-title">
              {selectedFile
                ? `Selected: ${selectedFile.name}`
                : "Drag & drop SAR image here, or click to browse"}
            </div>
            <p className="dropzone-sub">
              {selectedFile
                ? `${formatBytes(selectedFile.size)} · Ready to run through ${
                    activeModel?.id ?? "trained model"
                  }`
                : "Supports float32/complex .npy arrays, GeoTIFF (.tif/.tiff), and .png/.jpg previews"}
            </p>
          </div>

          {isNpySelected && (
            <label className="checkbox-label">
              <input
                type="checkbox"
                checked={addSyntheticSpeckle}
                onChange={(e) => setAddSyntheticSpeckle(e.target.checked)}
              />
              <span>
                Add synthetic Gamma speckle (check this if dropping a clean reference .npy patch)
              </span>
            </label>
          )}

          <div className="live-actions">
            <Button
              variant="primary"
              disabled={!selectedFile || !selectedCheckpoint || running || modelsStatus !== "ready"}
              onClick={() => void runOnUploadedFile()}
            >
              {running ? "Running model..." : "Run trained model"}
            </Button>
            {selectedFile && (
              <Button
                variant="secondary"
                disabled={running}
                onClick={() => {
                  setSelectedFile(null);
                  setInferError("");
                }}
              >
                Clear file
              </Button>
            )}
          </div>

          {samples.length > 0 && (
            <div className="live-samples">
              <span className="control-label">Or try a 1-click test patch (with L-look Gamma speckle):</span>
              <div className="checkbox-row">
                {samples.slice(0, 4).map((s) => (
                  <Button
                    key={s.name}
                    variant="secondary"
                    disabled={running || !selectedCheckpoint}
                    onClick={() => void runOnSample(s.name)}
                  >
                    {s.name}
                  </Button>
                ))}
              </div>
            </div>
          )}

          {inferError && (
            <div className="empty-state empty-state--error" role="alert">
              <strong className="empty-state-title">Inference error</strong>
              <p>{inferError}</p>
            </div>
          )}
        </div>

        {result && (
          <div className="viewer-stage" aria-label="Live inference output">
            <div className="viewer-controls">
              <div className="control-group">
                <label htmlFor="live-view-mode" className="control-label">
                  Display mode
                </label>
                <select
                  id="live-view-mode"
                  className="select-input"
                  value={viewMode}
                  onChange={(e) => setViewMode(e.target.value as "slider" | "triptych")}
                >
                  <option value="slider">Interactive split slider</option>
                  <option value="triptych">3-panel side-by-side</option>
                </select>
              </div>

              {viewMode === "slider" && (
                <>
                  <div className="control-group">
                    <label htmlFor="live-cmap-select" className="control-label">
                      Palette
                    </label>
                    <select
                      id="live-cmap-select"
                      className="select-input"
                      value={colormap}
                      onChange={(e) => setColormap(e.target.value as ColormapId)}
                    >
                      <option value="grayscale">Grayscale (SAR standard)</option>
                      <option value="viridis">Viridis (false color)</option>
                      <option value="inferno">Inferno (high contrast)</option>
                    </select>
                  </div>
                  <Button
                    variant={showRatio ? "primary" : "secondary"}
                    aria-pressed={showRatio}
                    onClick={() => setShowRatio((p) => !p)}
                  >
                    {showRatio ? "Showing ratio (I / R_hat)" : "Show ratio image"}
                  </Button>
                </>
              )}
            </div>

            {!result.is_radiometrically_valid && (
              <div className="summary-callout" role="status">
                <strong>Note:</strong> 8-bit PNG/JPG inputs lose raw Gamma speckle statistics; visual output is shown for demonstration only.
              </div>
            )}

            {viewMode === "slider" ? (
              <>
                <div
                  className="viewer-frame"
                  role="slider"
                  tabIndex={0}
                  aria-label="Live inference noisy vs despeckled split slider"
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={splitPct}
                  onKeyDown={handleSliderKeyDown}
                  onPointerDown={(e) => {
                    setDragging(true);
                    e.currentTarget.setPointerCapture?.(e.pointerId);
                    updateFromPointer(e);
                  }}
                  onPointerMove={(e) => {
                    if (dragging) updateFromPointer(e);
                  }}
                  onPointerUp={() => setDragging(false)}
                  onPointerCancel={() => setDragging(false)}
                >
                  <svg
                    className="viewer-svg"
                    viewBox={`0 0 ${imgW} ${imgH}`}
                    role="img"
                    aria-label={`Live result for ${result.input_name}`}
                  >
                    <defs>
                      <clipPath id={clipId}>
                        <rect x="0" y="0" width={splitX} height={imgH} />
                      </clipPath>
                      {colormap !== "grayscale" && !showRatio && (
                        <filter id={filterId} colorInterpolationFilters="sRGB">
                          <feComponentTransfer>
                            <feFuncR type="table" tableValues={SAR_COLORMAPS[colormap].r} />
                            <feFuncG type="table" tableValues={SAR_COLORMAPS[colormap].g} />
                            <feFuncB type="table" tableValues={SAR_COLORMAPS[colormap].b} />
                          </feComponentTransfer>
                        </filter>
                      )}
                    </defs>
                    <image
                      href={
                        showRatio
                          ? (result.ratio_slider_url ?? result.ratio_preview_url)
                          : result.despeckled_preview_url
                      }
                      x="0"
                      y="0"
                      width={imgW}
                      height={imgH}
                      preserveAspectRatio="none"
                      filter={
                        colormap !== "grayscale" && !showRatio ? `url(#${filterId})` : undefined
                      }
                    />
                    <image
                      href={result.noisy_preview_url}
                      x="0"
                      y="0"
                      width={imgW}
                      height={imgH}
                      preserveAspectRatio="none"
                      clipPath={`url(#${clipId})`}
                      filter={colormap !== "grayscale" ? `url(#${filterId})` : undefined}
                    />
                    <line
                      x1={splitX}
                      y1="0"
                      x2={splitX}
                      y2={imgH}
                      stroke="#C59B27"
                      strokeWidth="2.5"
                    />
                  </svg>
                </div>

                <div className="viewer-slider-bar">
                  <label htmlFor="live-range-input" className="control-label">
                    Split position
                  </label>
                  <input
                    id="live-range-input"
                    type="range"
                    className="viewer-range"
                    min={0}
                    max={100}
                    value={splitPct}
                    onChange={(e) => setSplitPct(clampSplit(Number(e.target.value)))}
                  />
                  <span className="mono-value">{`${splitPct}%`}</span>
                </div>

                <div className="viewer-legend">
                  <span>{`Left: Noisy Input (${result.input_name})`}</span>
                  <span>
                    {showRatio
                      ? "Right: Residual Ratio (I / R_hat)"
                      : `Right: Despeckled (${result.checkpoint})`}
                  </span>
                </div>
              </>
            ) : (
              <div className="live-triptych">
                <figure className="triptych-card">
                  <img src={result.noisy_preview_url} alt="Noisy SAR input" />
                  <figcaption>Noisy Input (Shared dB)</figcaption>
                </figure>
                <figure className="triptych-card">
                  <img src={result.despeckled_preview_url} alt="Despeckled SAR output" />
                  <figcaption>Despeckled Output (Shared dB)</figcaption>
                </figure>
                <figure className="triptych-card">
                  <img src={result.ratio_preview_url} alt="Ratio image I divided by R_hat" />
                  <figcaption>Residual Ratio (I / R_hat)</figcaption>
                </figure>
              </div>
            )}

            <div className="overview-secondary-strip">
              <div className="metric-cell">
                <span className="metric-cell-label">ENL (Noisy → Output)</span>
                <span className="metric-cell-value">
                  {`${result.metrics.ENL_noisy.toFixed(2)} → ${result.metrics.ENL_despeckled.toFixed(2)}`}
                </span>
                <span className="metric-cell-sub">Higher = smoother regions</span>
              </div>
              <div className="metric-cell">
                <span className="metric-cell-label">Edge Preservation (EPI)</span>
                <span className="metric-cell-value">{result.metrics.EPI.toFixed(4)}</span>
                <span className="metric-cell-sub">Near 1.0 preserves edges</span>
              </div>
              <div className="metric-cell">
                <span className="metric-cell-label">Ratio Mean / ENL</span>
                <span className="metric-cell-value">
                  {`${result.metrics.ratio_mean.toFixed(3)} / ${result.metrics.ratio_ENL.toFixed(2)}`}
                </span>
                <span className="metric-cell-sub">{`Ideal mean=1.0, ENL≈L=${result.L}`}</span>
              </div>
              {result.metrics.PSNR !== undefined && result.metrics.SSIM !== undefined ? (
                <div className="metric-cell">
                  <span className="metric-cell-label">PSNR / SSIM</span>
                  <span className="metric-cell-value">
                    {`${result.metrics.PSNR.toFixed(2)} dB / ${result.metrics.SSIM.toFixed(4)}`}
                  </span>
                  <span className="metric-cell-sub">Against clean .npy reference</span>
                </div>
              ) : (
                <div className="metric-cell">
                  <span className="metric-cell-label">Runtime &amp; Shape</span>
                  <span className="metric-cell-value">
                    {`${result.image_shape[0]}×${result.image_shape[1]} (${result.elapsed_ms} ms)`}
                  </span>
                  <span className="metric-cell-sub">{`Device: ${result.device}`}</span>
                </div>
              )}
            </div>

            <div className="live-actions">
              <Button
                variant="secondary"
                onClick={() =>
                  downloadDataUrl(result.despeckled_preview_url, `despeckled_${result.input_name}.png`)
                }
              >
                Download Despeckled PNG
              </Button>
              <Button
                variant="secondary"
                onClick={() =>
                  downloadDataUrl(result.ratio_preview_url, `ratio_${result.input_name}.png`)
                }
              >
                Download Ratio PNG
              </Button>
              <Button
                variant="secondary"
                onClick={() =>
                  downloadBase64Bytes(result.despeckled_npy_b64, `despeckled_${result.input_name}.npy`)
                }
              >
                Download Float32 .npy
              </Button>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
