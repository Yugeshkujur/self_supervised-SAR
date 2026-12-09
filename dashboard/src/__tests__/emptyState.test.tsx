import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { OverviewScreen } from "../components/overview/OverviewScreen";
import { RUN_REGISTRY } from "../lib/dataLoader";

describe("OverviewScreen empty and error states", () => {
  it("shows explicit 'No data found: run <command>' when result JSON is missing", () => {
    render(
      <OverviewScreen
        runs={RUN_REGISTRY}
        selectedRunId={RUN_REGISTRY[0]!.id}
        onSelectRun={() => {}}
        runState={{
          status: "missing",
          fileName: "real_a1_gamma_nll.json",
          command: "python evaluate.py --output results/real_a1_gamma_nll.json",
        }}
      />
    );

    expect(
      screen.getByRole("img", { name: /Machine Vision and Intelligence Lab/i })
    ).toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent(
      /No data found: run python evaluate\.py/
    );
  });

  it("shows explicit error alert when result JSON is malformed", () => {
    render(
      <OverviewScreen
        runs={RUN_REGISTRY}
        selectedRunId={RUN_REGISTRY[0]!.id}
        onSelectRun={() => {}}
        runState={{
          status: "error",
          fileName: "real_a1_gamma_nll.json",
          message: 'Malformed real_a1_gamma_nll.json: missing "git_commit".',
        }}
      />
    );

    expect(screen.getByRole("alert")).toHaveTextContent(/missing "git_commit"/);
  });
});
