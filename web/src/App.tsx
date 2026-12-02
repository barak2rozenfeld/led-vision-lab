import { useState } from "react";
import { About } from "./components/About";
import { CompareBoard } from "./components/CompareBoard";
import { DatasetExplorer } from "./components/DatasetExplorer";
import { DetectSection } from "./components/DetectSection";
import { Footer } from "./components/Footer";
import { Hero } from "./components/Hero";
import { Nav } from "./components/Nav";
import { Notebooks } from "./components/Notebooks";
import { Rationale } from "./components/Rationale";
import { UseCases } from "./components/UseCases";
import { WebcamSection } from "./components/WebcamSection";
import { useApiStatus } from "./hooks/useApiStatus";
import { useBackendData } from "./hooks/useBackendData";
import type { Sample } from "./types";

export default function App() {
  const { source, checking } = useApiStatus();
  const { methodStatus, stats, benchmark } = useBackendData(source);
  // A fresh object each time so picking the same sample twice still triggers detection.
  const [requested, setRequested] = useState<Sample | null>(null);

  return (
    <div className="min-h-screen overflow-x-hidden bg-ink-950">
      <Nav source={source} checking={checking} />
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
      <Footer />
    </div>
  );
}
