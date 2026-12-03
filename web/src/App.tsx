import { useEffect, useState } from "react";
import { About } from "./components/About";
import { CompareBoard } from "./components/CompareBoard";
import { DatasetExplorer } from "./components/DatasetExplorer";
import { DetectSection } from "./components/DetectSection";
import { Footer } from "./components/Footer";
import { Hero } from "./components/Hero";
import { ModelPage } from "./components/ModelPage";
import { Nav } from "./components/Nav";
import { Notebooks } from "./components/Notebooks";
import { Rationale } from "./components/Rationale";
import { UseCases } from "./components/UseCases";
import { WebcamSection } from "./components/WebcamSection";
import { useApiStatus } from "./hooks/useApiStatus";
import { useBackendData } from "./hooks/useBackendData";
import type { MethodId, Sample } from "./types";

const MODEL_IDS = new Set<MethodId>(["hsv", "template", "knn", "cnn", "yolo", "yolo_s"]);

/** Lightweight hash router: `#/model/<id>` opens a model page, anything else is the one-pager. */
function useHashRoute(): MethodId | null {
  const parse = (): MethodId | null => {
    const match = window.location.hash.match(/^#\/model\/([a-z_]+)$/);
    const id = match?.[1] as MethodId | undefined;
    return id && MODEL_IDS.has(id) ? id : null;
  };
  const [route, setRoute] = useState<MethodId | null>(parse);
  useEffect(() => {
    const onChange = () => {
      setRoute(parse());
      // Returning to the one-pager with a section anchor: scroll to it once rendered.
      const anchor = window.location.hash.match(/^#([a-z-]+)$/)?.[1];
      if (anchor) {
        requestAnimationFrame(() => {
          if (anchor === "top") window.scrollTo({ top: 0, behavior: "smooth" });
          else document.getElementById(anchor)?.scrollIntoView({ behavior: "smooth" });
        });
      }
    };
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);
  return route;
}

export default function App() {
  const { source, checking } = useApiStatus();
  const { methodStatus, stats, benchmark } = useBackendData(source);
  // A fresh object each time so picking the same sample twice still triggers detection.
  const [requested, setRequested] = useState<Sample | null>(null);
  const modelRoute = useHashRoute();

  return (
    <div className="min-h-screen overflow-x-hidden bg-ink-950">
      <Nav source={source} checking={checking} />
      {modelRoute ? (
        <ModelPage id={modelRoute} methodStatus={methodStatus} benchmark={benchmark} />
      ) : (
        <main>
          <Hero stats={stats?.data ?? null} />
          <Rationale />
          <DetectSection source={source} methodStatus={methodStatus} requestedSample={requested} />
          <WebcamSection source={source} methodStatus={methodStatus} />
          <DatasetExplorer stats={stats} onDetect={(sample) => setRequested({ ...sample })} />
          <CompareBoard benchmark={benchmark} methodStatus={methodStatus} />
          <Notebooks />
          <UseCases />
          <About />
        </main>
      )}
      <Footer />
    </div>
  );
}
