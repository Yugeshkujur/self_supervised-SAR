import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { LiveInferenceScreen } from "../components/live/LiveInferenceScreen";

describe("LiveInferenceScreen drag and drop", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("loads trained checkpoints, accepts dropped file, and displays despeckled result", async () => {
    const user = userEvent.setup();
    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.endsWith("/api/models")) {
        return new Response(
          JSON.stringify({
            models: [
              {
                id: "gamma_nll__L1__ws1__seed42/best.pt",
                label: "Gamma NLL (Main Model) [best] — loss=gamma_nll, L=1, ws=True",
                loss: "gamma_nll",
                L: 1,
                whitening: true,
                base_channels: 64,
                depth: 4,
                input_domain: "log",
                size_mb: 88.2,
              },
            ],
            samples: [{ name: "clean_0000.npy", label: "SEN12MS Test Patch (clean_0000)" }],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }
      if (url.endsWith("/api/infer")) {
        return new Response(
          JSON.stringify({
            checkpoint: "gamma_nll__L1__ws1__seed42/best.pt",
            input_name: "sar_patch.npy",
            input_format: ".npy",
            input_dtype: "float32",
            image_shape: [256, 256],
            is_radiometrically_valid: true,
            L: 1,
            input_domain: "log",
            whitening_note: "Skipped for intensity",
            device: "cpu",
            elapsed_ms: 142.5,
            preview_db_range: [-15.2, 2.4],
            metrics: {
              ratio_mean: 0.991,
              ratio_std: 0.95,
              ratio_ENL: 1.03,
              EPI: 0.9421,
              ENL_noisy: 1.02,
              ENL_despeckled: 31.4,
            },
            noisy_preview_url: "data:image/png;base64,AA==",
            despeckled_preview_url: "data:image/png;base64,BB==",
            ratio_preview_url: "data:image/png;base64,CC==",
            despeckled_npy_b64: "AAAA",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }
      throw new Error(`Unexpected fetch ${url}`);
    });

    render(<LiveInferenceScreen />);

    await waitFor(() => {
      expect(screen.getByLabelText(/Trained checkpoint/i)).toHaveValue(
        "gamma_nll__L1__ws1__seed42/best.pt"
      );
    });

    const dropzone = screen.getByRole("button", {
      name: /Drag and drop input SAR image/i,
    });
    const file = new File([new Uint8Array([1, 2, 3, 4])], "sar_patch.npy", {
      type: "application/octet-stream",
    });

    fireEvent.drop(dropzone, {
      dataTransfer: { files: [file] },
    });

    expect(screen.getByText(/Selected: sar_patch\.npy/i)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Run trained model/i }));

    await waitFor(() => {
      expect(screen.getByLabelText(/Live inference output/i)).toBeInTheDocument();
    });
    expect(screen.getByText("1.02 → 31.40")).toBeInTheDocument();
    expect(screen.getByText("0.9421")).toBeInTheDocument();
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });
});
