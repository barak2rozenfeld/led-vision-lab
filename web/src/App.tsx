import { useEffect, useState } from "react";
import { Footer } from "./components/Footer";
import { ModelPage } from "./components/ModelPage";
import { Nav } from "./components/Nav";
import { ApiPage } from "./pages/ApiPage";
import { DatasetPage } from "./pages/DatasetPage";
import { HomePage } from "./pages/HomePage";
import { MethodsPage } from "./pages/MethodsPage";
import { UseCasesPage } from "./pages/UseCasesPage";
import { activePage, routeKey, useRoute } from "./router";
import { useApiStatus } from "./hooks/useApiStatus";
import { useBackendData } from "./hooks/useBackendData";
import type { Sample } from "./types";

export default function App() {
  const route = useRoute();
  const { source, checking } = useApiStatus();
  const { methodStatus, stats, benchmark } = useBackendData(source);
  // A fresh object each time so picking the same sample twice still triggers detection.
  const [requested, setRequested] = useState<Sample | null>(null);

  // Scroll to the top whenever we switch page (keyed so in-page anchors don't reset it).
  const key = routeKey(route);
  useEffect(() => {
    window.scrollTo({ top: 0 });
  }, [key]);

  // Picking a dataset sample runs it in the Home page's live detector.
  const handleDetect = (sample: Sample) => {
    setRequested({ ...sample });
    window.location.hash = "#/";
    window.setTimeout(() => {
      document.getElementById("detect")?.scrollIntoView({ behavior: "smooth" });
    }, 120);
  };

  return (
    <div className="min-h-screen overflow-x-hidden bg-ink-950">
      <Nav active={activePage(route)} source={source} checking={checking} />

      {route.page === "home" && (
        <HomePage
          stats={stats}
          source={source}
          methodStatus={methodStatus}
          requestedSample={requested}
        />
      )}
      {route.page === "use-cases" && <UseCasesPage />}
      {route.page === "methods" && (
        <MethodsPage benchmark={benchmark} methodStatus={methodStatus} />
      )}
      {route.page === "method" && (
        <ModelPage id={route.id} methodStatus={methodStatus} benchmark={benchmark} />
      )}
      {route.page === "dataset" && <DatasetPage stats={stats} onDetect={handleDetect} />}
      {route.page === "api" && <ApiPage />}

      <Footer />
    </div>
  );
}
