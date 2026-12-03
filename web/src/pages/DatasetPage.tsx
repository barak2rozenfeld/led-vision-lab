import { DatasetExplorer } from "../components/DatasetExplorer";
import { Notebooks } from "../components/Notebooks";
import type { Sourced } from "../hooks/useBackendData";
import type { DatasetStats, Sample } from "../types";

export function DatasetPage({
  stats,
  onDetect,
}: {
  stats: Sourced<DatasetStats> | null;
  onDetect: (sample: Sample) => void;
}) {
  return (
    <main>
      <DatasetExplorer stats={stats} onDetect={onDetect} />
      <Notebooks />
    </main>
  );
}
