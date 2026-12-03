import { CompareBoard } from "../components/CompareBoard";
import { MethodMetrics } from "../components/MethodMetrics";
import { Section } from "../components/ui";
import type { Sourced } from "../hooks/useBackendData";
import type { BenchmarkReport, MethodId, MethodStatus } from "../types";

export function MethodsPage({
  benchmark,
  methodStatus,
}: {
  benchmark: Sourced<BenchmarkReport> | null;
  methodStatus: Partial<Record<MethodId, MethodStatus>> | null;
}) {
  return (
    <main>
      <CompareBoard benchmark={benchmark} methodStatus={methodStatus} />
      {benchmark?.data && Object.keys(benchmark.data.methods).length > 0 && (
        <Section
          id="matrix"
          eyebrow="Per-method scorecard"
          title={
            <>
              Confusion matrix <span className="text-on">for every method.</span>
            </>
          }
          subtitle="Each scorecard breaks the same test split into true/false ON and OFF — so you can see exactly where a method trades a missed LED (false OFF) against a false alarm (false ON), alongside its headline metrics."
        >
          <MethodMetrics benchmark={benchmark} />
        </Section>
      )}
    </main>
  );
}
