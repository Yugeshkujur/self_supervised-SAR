import { useId, useState, type KeyboardEvent, type PointerEvent } from "react";
import type { LoadState, PreviewManifest } from "../../types/results";
import { Badge } from "../ui/Badge";
import { Button } from "../ui/Button";
import { EmptyState } from "../ui/EmptyState";
import { SectionHeader } from "../ui/SectionHeader";

interface ImageViewerScreenProps {
  manifestState: LoadState<PreviewManifest>;
  className?: string;
}

type ColormapId = "grayscale" | "viridis" | "inferno";

const COLORMAPS: Record<
  Exclude<ColormapId, "grayscale">,
  { r: string; g: string; b: string }
> = {
  viridis: {
    r: "0.2670 0.2823 0.2788 0.2590 0.2297 0.1994 0.1727 0.1490 0.1276 0.1206 0.1579 0.2461 0.3692 0.5160 0.6785 0.8456 0.9932",
    g: "0.0049 0.0950 0.1755 0.2515 0.3224 0.3876 0.4488 0.5081 0.5669 0.6258 0.6838 0.7389 0.7889 0.8312 0.8637 0.8873 0.9062",
    b: "0.3294 0.4173 0.4834 0.5247 0.5457 0.5546 0.5579 0.5573 0.5506 0.5335 0.5017 0.4520 0.3829 0.2943 0.1895 0.0997 0.1439",
  },
  inferno: {
    r: "0.0015 0.0423 0.1293 0.2383 0.3415 0.4412 0.5409 0.6401 0.7357 0.8224 0.8943 0.9470 0.9784 0.9879 0.9746 0.9476 0.9884",
    g: "0.0005 0.0281 0.0473 0.0366 0.0623 0.0993 0.1347 0.1714 0.2159 0.2752 0.3534 0.4492 0.5579 0.6753 0.7977 0.9174 0.9984",
    b: "0.0139 0.1411 0.2908 0.3964 0.4294 0.4316 0.4151 0.3811 0.3302 0.2661 0.1936 0.1153 0.0349 0.0653 0.2063 0.4107 0.6449",
  },
};

function clampSplit(val: number): number {
  return Math.max(0, Math.min(100, Math.round(val)));
}

export function ImageViewerScreen({
  manifestState,
  className = "",
}: ImageViewerScreenProps) {
  const [sceneId, setSceneId] = useState<string>("");
  const [methodId, setMethodId] = useState<string>("");
  const [colormap, setColormap] = useState<ColormapId>("viridis");
  const [showRatio, setShowRatio] = useState<boolean>(false);
  const [independentStretch, setIndependentStretch] = useState<boolean>(false);
  const [splitPct, setSplitPct] = useState<number>(50);
  const [dragging, setDragging] = useState<boolean>(false);
  const clipId = useId();
  const filterId = useId();

  if (manifestState.status === "loading") {
    return (
      <section id="panel-viewer" aria-label="Image viewer" className={className}>
        <SectionHeader
          title="Noisy vs despeckled viewer"
          description="Interactive comparison slider across real Sentinel-1 test patches."
        />
        <EmptyState
          kind="loading"
          title="Loading test patch previews"
          message="Fetching preview manifest..."
        />
      </section>
    );
  }

  if (manifestState.status === "missing") {
    return (
      <section id="panel-viewer" aria-label="Image viewer" className={className}>
        <SectionHeader
          title="Noisy vs despeckled viewer"
          description="Interactive comparison slider across real Sentinel-1 test patches."
        />
        <EmptyState
          kind="missing"
          title={`Missing file: ${manifestState.fileName}`}
          message="Preview PNGs have not been exported from the test patches yet."
          command={manifestState.command}
        />
      </section>
    );
  }

  if (manifestState.status === "error") {
    return (
      <section id="panel-viewer" aria-label="Image viewer" className={className}>
        <SectionHeader
          title="Noisy vs despeckled viewer"
          description="Interactive comparison slider across real Sentinel-1 test patches."
        />
        <EmptyState
          kind="error"
          title={`Invalid preview manifest: ${manifestState.fileName}`}
          message={manifestState.message}
        />
      </section>
    );
  }

  const scenes = manifestState.data.scenes;
  const activeScene = scenes.find((s) => s.id === sceneId) ?? scenes[0]!;
  const activeMethod =
    activeScene.methods.find((m) => m.id === methodId) ?? activeScene.methods[0]!;

  const rightUrl = showRatio
    ? activeMethod.ratioUrl
    : independentStretch && activeMethod.despeckledStretchedUrl
      ? activeMethod.despeckledStretchedUrl
      : activeMethod.despeckledUrl;
  const rightLabel = showRatio
    ? `${activeMethod.label} ratio image (I / R_hat)`
    : `${activeMethod.label} despeckled (${
        independentStretch && activeMethod.despeckledStretchedUrl
          ? "independent 2–98% stretch"
          : "shared noisy dB scale"
      })`;

  const splitX = (splitPct / 100) * 256;

  function updateFromPointer(e: PointerEvent<HTMLDivElement>) {
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0) return;
    const ratio = ((e.clientX - rect.left) / rect.width) * 100;
    setSplitPct(clampSplit(ratio));
  }

  function handleSliderKeyDown(e: KeyboardEvent<HTMLDivElement>) {
    const step = e.shiftKey ? 1 : 5;
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      setSplitPct((v) => clampSplit(v - step));
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      setSplitPct((v) => clampSplit(v + step));
    } else if (e.key === "PageDown") {
      e.preventDefault();
      setSplitPct((v) => clampSplit(v - 15));
    } else if (e.key === "PageUp") {
      e.preventDefault();
      setSplitPct((v) => clampSplit(v + 15));
    } else if (e.key === "Home") {
      e.preventDefault();
      setSplitPct(0);
    } else if (e.key === "End") {
      e.preventDefault();
      setSplitPct(100);
    }
  }

  return (
    <section id="panel-viewer" aria-label="Image viewer" className={className}>
      <SectionHeader
        title="Noisy vs despeckled viewer"
        description="Inspect speckle suppression and structure preservation on real Sentinel-1 IW GRDH patches (default: same 2nd–98th percentile dB scale as noisy)."
        actions={
          <div className="checkbox-row">
            {activeScene.sceneId ? (
              <Badge variant="burgundy">{activeScene.sceneId}</Badge>
            ) : null}
            {activeScene.split ? (
              <Badge variant="burgundy">{`split: ${activeScene.split}`}</Badge>
            ) : null}
            <Badge variant="accent">{activeScene.sourcePatch}</Badge>
          </div>
        }
      />

      <div className="viewer-controls">
        <div className="control-group">
          <label htmlFor="viewer-scene-select" className="control-label">
            Test ROI patch
          </label>
          <select
            id="viewer-scene-select"
            className="select-input"
            value={activeScene.id}
            onChange={(e) => setSceneId(e.target.value)}
          >
            {scenes.map((s) => (
              <option key={s.id} value={s.id}>
                {s.label}
              </option>
            ))}
          </select>
        </div>

        <div className="control-group">
          <label htmlFor="viewer-method-select" className="control-label">
            Method
          </label>
          <select
            id="viewer-method-select"
            className="select-input"
            value={activeMethod.id}
            onChange={(e) => setMethodId(e.target.value)}
          >
            {activeScene.methods.map((m) => (
              <option key={m.id} value={m.id}>
                {m.label}
              </option>
            ))}
          </select>
        </div>

        <div className="control-group">
          <label htmlFor="viewer-cmap-select" className="control-label">
            Palette
          </label>
          <select
            id="viewer-cmap-select"
            className="select-input"
            value={colormap}
            onChange={(e) => setColormap(e.target.value as ColormapId)}
          >
            <option value="viridis">Viridis (false color)</option>
            <option value="inferno">Inferno (high contrast)</option>
            <option value="grayscale">Grayscale (SAR standard)</option>
          </select>
        </div>

        <Button
          variant={showRatio ? "primary" : "secondary"}
          aria-pressed={showRatio}
          onClick={() => setShowRatio((prev) => !prev)}
        >
          {showRatio ? "Showing ratio image (I / R_hat)" : "Show ratio image"}
        </Button>

        {!showRatio && activeMethod.despeckledStretchedUrl ? (
          <Button
            variant={independentStretch ? "primary" : "secondary"}
            aria-pressed={independentStretch}
            onClick={() => setIndependentStretch((prev) => !prev)}
          >
            {independentStretch
              ? "Stretch: Independent 2–98%"
              : "Stretch: Same dB scale (default)"}
          </Button>
        ) : null}
      </div>

      <div className="viewer-stage">
        <div
          className="viewer-frame"
          role="slider"
          tabIndex={0}
          aria-label="Comparison split slider between noisy and despeckled SAR image"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={splitPct}
          aria-valuetext={`${splitPct}% noisy left, ${100 - splitPct}% ${rightLabel} right`}
          data-split={splitPct}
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
            viewBox="0 0 256 256"
            role="img"
            aria-label={`SAR patch ${activeScene.label}: left ${splitPct}% noisy input, right ${100 - splitPct}% ${rightLabel}`}
          >
            <defs>
              <clipPath id={clipId}>
                <rect x="0" y="0" width={splitX} height="256" />
              </clipPath>
              {colormap !== "grayscale" && (
                <filter id={filterId} colorInterpolationFilters="sRGB">
                  <feComponentTransfer>
                    <feFuncR type="table" tableValues={COLORMAPS[colormap].r} />
                    <feFuncG type="table" tableValues={COLORMAPS[colormap].g} />
                    <feFuncB type="table" tableValues={COLORMAPS[colormap].b} />
                  </feComponentTransfer>
                </filter>
              )}
            </defs>
            <image
              href={rightUrl}
              x="0"
              y="0"
              width="256"
              height="256"
              preserveAspectRatio="none"
              filter={colormap !== "grayscale" ? `url(#${filterId})` : undefined}
            />
            <image
              href={activeScene.noisyUrl}
              x="0"
              y="0"
              width="256"
              height="256"
              preserveAspectRatio="none"
              clipPath={`url(#${clipId})`}
              filter={colormap !== "grayscale" ? `url(#${filterId})` : undefined}
            />
            <line
              x1={splitX}
              y1="0"
              x2={splitX}
              y2="256"
              stroke="#C59B27"
              strokeWidth="2.5"
            />
          </svg>
        </div>

        <div className="viewer-slider-bar">
          <label htmlFor="viewer-range-input" className="control-label">
            Split position
          </label>
          <input
            id="viewer-range-input"
            type="range"
            className="viewer-range"
            min={0}
            max={100}
            value={splitPct}
            aria-label="Split position percentage"
            onChange={(e) => setSplitPct(clampSplit(Number(e.target.value)))}
          />
          <span className="mono-value">{`${splitPct}%`}</span>
        </div>

        <div className="viewer-legend">
          <span>{`Left: Noisy Sentinel-1 (${activeScene.label})`}</span>
          <span>{`Right: ${rightLabel}`}</span>
        </div>
      </div>
    </section>
  );
}
