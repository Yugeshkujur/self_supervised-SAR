import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { ImageViewerScreen } from "../components/viewer/ImageViewerScreen";
import type { PreviewManifest } from "../types/results";

const SAMPLE_MANIFEST: PreviewManifest = {
  scenes: [
    {
      id: "water_garda",
      label: "Lake Garda (Water)",
      sourcePatch: "test_000120.npy",
      sceneId: "S1A_IW_GRDH_1SDV_20240825T052731",
      split: "test",
      noisyUrl: "/data/previews/water_garda_noisy.png",
      methods: [
        {
          id: "real_a1_gamma_nll",
          label: "Ours A1 (Gamma NLL)",
          despeckledUrl: "/data/previews/water_garda_real_a1_gamma_nll.png",
          despeckledStretchedUrl: "/data/previews/water_garda_real_a1_gamma_nll_stretched.png",
          ratioUrl: "/data/previews/water_garda_real_a1_gamma_nll_ratio.png",
        },
        {
          id: "baseline_sar2sar",
          label: "Baseline — SAR2SAR",
          despeckledUrl: "/data/previews/water_garda_baseline_sar2sar.png",
          despeckledStretchedUrl: "/data/previews/water_garda_baseline_sar2sar_stretched.png",
          ratioUrl: "/data/previews/water_garda_baseline_sar2sar_ratio.png",
        },
      ],
    },
  ],
};

describe("ImageViewerScreen", () => {
  it("supports keyboard slider navigation (ArrowRight, ArrowLeft, Home, End)", () => {
    render(
      <ImageViewerScreen manifestState={{ status: "ready", data: SAMPLE_MANIFEST }} />
    );

    const slider = screen.getByRole("slider", {
      name: /Comparison split slider/i,
    });
    expect(slider).toHaveAttribute("aria-valuenow", "50");

    slider.focus();
    fireEvent.keyDown(slider, { key: "ArrowRight" });
    expect(slider).toHaveAttribute("aria-valuenow", "55");

    fireEvent.keyDown(slider, { key: "ArrowLeft", shiftKey: true });
    expect(slider).toHaveAttribute("aria-valuenow", "54");

    fireEvent.keyDown(slider, { key: "Home" });
    expect(slider).toHaveAttribute("aria-valuenow", "0");

    fireEvent.keyDown(slider, { key: "End" });
    expect(slider).toHaveAttribute("aria-valuenow", "100");
  });

  it("toggles ratio image and method selection", async () => {
    const user = userEvent.setup();
    render(
      <ImageViewerScreen manifestState={{ status: "ready", data: SAMPLE_MANIFEST }} />
    );

    const ratioBtn = screen.getByRole("button", { name: /Show ratio image/i });
    expect(ratioBtn).toHaveAttribute("aria-pressed", "false");

    await user.click(ratioBtn);
    expect(ratioBtn).toHaveAttribute("aria-pressed", "true");
    expect(
      screen.getByText(/Right: Ours A1 \(Gamma NLL\) ratio image \(I \/ R_hat\)/i)
    ).toBeInTheDocument();

    await user.selectOptions(
      screen.getByLabelText(/Method/i),
      "baseline_sar2sar"
    );
    expect(screen.getByText(/Baseline — SAR2SAR ratio image/i)).toBeInTheDocument();

    const cmapSelect = screen.getByLabelText(/Palette/i);
    await user.selectOptions(cmapSelect, "grayscale");
    expect((cmapSelect as HTMLSelectElement).value).toBe("grayscale");
  });

  it("shows scene ID and split and toggles independent stretch from shared dB default", async () => {
    const user = userEvent.setup();
    render(
      <ImageViewerScreen manifestState={{ status: "ready", data: SAMPLE_MANIFEST }} />
    );

    expect(screen.getByText("S1A_IW_GRDH_1SDV_20240825T052731")).toBeInTheDocument();
    expect(screen.getByText("split: test")).toBeInTheDocument();

    const stretchBtn = screen.getByRole("button", { name: /Stretch: Same dB scale/i });
    expect(stretchBtn).toHaveAttribute("aria-pressed", "false");
    await user.click(stretchBtn);
    expect(stretchBtn).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByText(/independent 2–98% stretch/i)).toBeInTheDocument();
  });

  it("renders explicit empty state when preview manifest is missing", () => {
    render(
      <ImageViewerScreen
        manifestState={{
          status: "missing",
          fileName: "previews/manifest.json",
          command: "python scripts/export_previews.py",
        }}
      />
    );
    expect(screen.getByRole("status")).toHaveTextContent(
      /No data found: run python scripts\/export_previews\.py/
    );
  });
});
