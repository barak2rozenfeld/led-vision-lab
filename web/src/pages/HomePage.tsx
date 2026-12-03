import { About } from "../components/About";
import { DetectSection } from "../components/DetectSection";
import { Hero } from "../components/Hero";
import { Rationale } from "../components/Rationale";
import { WebcamSection } from "../components/WebcamSection";
import type { Sourced } from "../hooks/useBackendData";
import type { DatasetStats, MethodId, MethodStatus, ResultSource, Sample } from "../types";

export function HomePage({
  stats,
  source,
  methodStatus,
  requestedSample,
}: {
  stats: Sourced<DatasetStats> | null;
  source: ResultSource;
  methodStatus: Partial<Record<MethodId, MethodStatus>> | null;
  requestedSample: Sample | null;
}) {
  return (
    <main>
      <Hero stats={stats?.data ?? null} />
      <Rationale />
      <DetectSection source={source} methodStatus={methodStatus} requestedSample={requestedSample} />
      <WebcamSection source={source} methodStatus={methodStatus} />
      <About />
    </main>
  );
}
