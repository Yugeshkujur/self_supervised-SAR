import { describe, expect, it } from "vitest";
import { RUN_REGISTRY, loadRunResult, normalizeRun } from "../lib/dataLoader";

describe("dataLoader", () => {
  it("normalizes a valid real GRD result JSON", async () => {
    const desc = RUN_REGISTRY[0]!;
    const mockPayload = {
      git_commit: "abc123",
      checkpoint: "checkpoints/real_s1/real_a1_gamma_nll/best.pt",
      config: { loss: "gamma_nll", L: 5, seed: 42 },
      test_dir: "data/processed/patches_real_grd/test",
      L: 5,
      noisy_L: 5,
      n_patches: 1482,
      status: "ok",
      Touzi_EPI_mean: 0.96,
      Touzi_EPI_std: 0.01,
      grad_ratio_legacy: 0.5124,
      ratio_mean: 0.9905,
      ratio_std: 0.32,
      ratio_enl: 9.1,
      ratio_grad_corr_mean: -0.01,
      RadBias_mean: 0.9273,
      RadBias_std: 0.12,
      rois: {
        mean_water: {
          ENL_noisy: 7.69,
          ENL_despeckled: 449.0,
          RadiometricBias: 1.0188,
          Touzi_EPI: 0.96,
          grad_ratio_legacy: 0.057,
          ratio_mean: 0.9769,
          ratio_enl: 8.61,
          ratio_grad_corr: -0.01,
        },
      },
    };

    const fetcher: typeof fetch = async () =>
      new Response(JSON.stringify(mockPayload), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });

    const state = await loadRunResult(desc, fetcher);
    expect(state.status).toBe("ready");
    if (state.status === "ready") {
      expect(state.data.enl).toBe(449.0);
      expect(state.data.radBias).toBe(0.9273);
      expect(state.data.epi).toBe(0.96);
      expect(state.data.noisyL).toBe(5);
      expect(state.data.gitCommit).toBe("abc123");
    }
  });

  it("returns explicit missing state when file is 404", async () => {
    const desc = RUN_REGISTRY[0]!;
    const fetcher: typeof fetch = async () => new Response("", { status: 404 });
    const state = await loadRunResult(desc, fetcher);
    expect(state.status).toBe("missing");
    if (state.status === "missing") {
      expect(state.command).toContain("evaluate.py");
    }
  });

  it("returns clear error on malformed JSON syntax", async () => {
    const desc = RUN_REGISTRY[0]!;
    const fetcher: typeof fetch = async () => new Response("{bad json", { status: 200 });
    const state = await loadRunResult(desc, fetcher);
    expect(state.status).toBe("error");
    if (state.status === "error") {
      expect(state.message).toMatch(/Malformed JSON/i);
    }
  });

  it("throws validation error when required fields are missing", () => {
    const desc = RUN_REGISTRY[0]!;
    expect(() => normalizeRun(desc, { git_commit: "abc" })).toThrow(/Malformed/);
  });
});
