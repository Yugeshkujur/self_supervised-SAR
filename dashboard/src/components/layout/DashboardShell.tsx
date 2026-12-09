import type { ReactNode } from "react";
import type { ScreenId } from "../../types/results";

interface NavItem {
  id: ScreenId;
  label: string;
}

const NAV_ITEMS: readonly NavItem[] = [
  { id: "overview", label: "Overview" },
  { id: "live", label: "Live inference" },
  { id: "viewer", label: "Image viewer" },
  { id: "experiments", label: "Experiment table" },
  { id: "training", label: "Training monitor" },
  { id: "bias", label: "Radiometric bias" },
];

interface DashboardShellProps {
  activeScreen: ScreenId;
  onSelectScreen: (screen: ScreenId) => void;
  children: ReactNode;
  className?: string;
}

export function DashboardShell({
  activeScreen,
  onSelectScreen,
  children,
  className = "",
}: DashboardShellProps) {
  return (
    <div className={`app-shell ${className}`.trim()}>
      <a className="skip-link" href="#main-content">
        Skip to main content
      </a>

      <header className="app-header">
        <div className="app-header-inner">
          <div className="app-title-row">
            <div>
              <h1 className="app-title">Self-Supervised SAR Despeckling</h1>
              <p className="app-subtitle">
                Exact Gamma statistics and spectral whitening observatory (Sentinel-1 &amp; synthetic)
              </p>
            </div>
          </div>

          <nav className="nav-tabs" aria-label="Dashboard screens" role="tablist">
            {NAV_ITEMS.map((item) => {
              const selected = item.id === activeScreen;
              return (
                <button
                  key={item.id}
                  type="button"
                  role="tab"
                  aria-selected={selected}
                  aria-controls={`panel-${item.id}`}
                  id={`tab-${item.id}`}
                  className="nav-tab"
                  onClick={() => onSelectScreen(item.id)}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      <main
        id="main-content"
        className="app-main"
        role="tabpanel"
        aria-labelledby={`tab-${activeScreen}`}
      >
        {children}
      </main>
    </div>
  );
}
