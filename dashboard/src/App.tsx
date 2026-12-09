import { useEffect, useState } from "react";
import { RadiometricBiasScreen } from "./components/bias/RadiometricBiasScreen";
import { ExperimentTableScreen } from "./components/experiments/ExperimentTableScreen";
import { DashboardShell } from "./components/layout/DashboardShell";
import { LiveInferenceScreen } from "./components/live/LiveInferenceScreen";
import { OverviewScreen } from "./components/overview/OverviewScreen";
import { TrainingMonitorScreen } from "./components/training/TrainingMonitorScreen";
import { ImageViewerScreen } from "./components/viewer/ImageViewerScreen";
import { RUN_REGISTRY, loadPreviewManifest, loadRunResult } from "./lib/dataLoader";
import { LOG_REGISTRY, loadTrainingLog } from "./lib/logParser";
import type {
  LoadState,
  NormalizedRunSummary,
  PreviewManifest,
  ScreenId,
  TrainingLogRun,
} from "./types/results";

export function App() {
  const [activeScreen, setActiveScreen] = useState<ScreenId>("overview");
  const [selectedRunId, setSelectedRunId] = useState<string>(
    RUN_REGISTRY[0]?.id ?? "real_a1_gamma_nll"
  );
  const [runStates, setRunStates] = useState<
    Record<string, LoadState<NormalizedRunSummary>>
  >({});
  const [manifestState, setManifestState] = useState<LoadState<PreviewManifest>>({
    status: "loading",
  });
  const [logStates, setLogStates] = useState<Record<string, LoadState<TrainingLogRun>>>(
    {}
  );

  useEffect(() => {
    let cancelled = false;
    async function loadAll() {
      const [runEntries, manifest, logEntries] = await Promise.all([
        Promise.all(
          RUN_REGISTRY.map(async (desc) => [desc.id, await loadRunResult(desc)] as const)
        ),
        loadPreviewManifest(),
        Promise.all(
          LOG_REGISTRY.map(async (desc) => [desc.id, await loadTrainingLog(desc)] as const)
        ),
      ]);
      if (!cancelled) {
        setRunStates(Object.fromEntries(runEntries));
        setManifestState(manifest);
        setLogStates(Object.fromEntries(logEntries));
      }
    }
    void loadAll();
    return () => {
      cancelled = true;
    };
  }, []);

  const currentRunState: LoadState<NormalizedRunSummary> = runStates[selectedRunId] ?? {
    status: "loading",
  };

  return (
    <DashboardShell activeScreen={activeScreen} onSelectScreen={setActiveScreen}>
      {activeScreen === "overview" && (
        <OverviewScreen
          runs={RUN_REGISTRY}
          selectedRunId={selectedRunId}
          onSelectRun={setSelectedRunId}
          runState={currentRunState}
        />
      )}

      {activeScreen === "live" && <LiveInferenceScreen />}

      {activeScreen === "viewer" && (
        <ImageViewerScreen manifestState={manifestState} />
      )}

      {activeScreen === "experiments" && (
        <ExperimentTableScreen runs={RUN_REGISTRY} runStates={runStates} />
      )}

      {activeScreen === "training" && (
        <TrainingMonitorScreen logRegistry={LOG_REGISTRY} logStates={logStates} />
      )}

      {activeScreen === "bias" && (
        <RadiometricBiasScreen runs={RUN_REGISTRY} runStates={runStates} />
      )}
    </DashboardShell>
  );
}

export default App;
