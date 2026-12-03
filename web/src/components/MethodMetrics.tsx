import { motion } from "framer-motion";
import { ChevronRight } from "lucide-react";
import { METHOD_BY_ID } from "../data/methods";
import type { Sourced } from "../hooks/useBackendData";
import type { BenchmarkReport, BinaryMetrics, MethodBenchmark, MethodId } from "../types";

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

/** One quadrant of the 2x2 confusion matrix. */
function Cell({
  label,
  value,
  total,
  tone,
}: {
  label: string;
  value: number;
  total: number;
  tone: "good" | "false-on" | "false-off";
}) {
  const share = total > 0 ? (value / total) * 100 : 0;
  const styles = {
    good: "border-on/30 bg-on/10 text-on",
    "false-on": "border-off/30 bg-off/10 text-off",
    "false-off": "border-amber/30 bg-amber/10 text-amber",
  }[tone];
  return (
    <div className={`flex flex-col gap-1 rounded-xl border p-3 ${styles}`}>
      <span className="font-mono text-[10px] tracking-wider text-slate-400 uppercase">{label}</span>
      <span className="font-mono text-2xl font-bold">{value.toLocaleString("en-US")}</span>
      <span className="font-mono text-[10px] text-slate-500">{share.toFixed(1)}% of images</span>
    </div>
  );
}

function ConfusionMatrix({ overall }: { overall: BinaryMetrics }) {
  const { tp, tn, fp, fn } = overall.confusion;
  const total = overall.n;
  return (
    <div>
      <div className="mb-2 grid grid-cols-[auto_1fr_1fr] items-center gap-2 font-mono text-[10px] tracking-wider text-slate-500 uppercase">
        <span />
        <span className="text-center">Predicted ON</span>
        <span className="text-center">Predicted OFF</span>
      </div>
      <div className="grid grid-cols-[auto_1fr_1fr] items-stretch gap-2">
        <span className="flex items-center font-mono text-[10px] tracking-wider text-slate-500 uppercase [writing-mode:vertical-rl] rotate-180">
          Actual ON
        </span>
        <Cell label="True ON" value={tp} total={total} tone="good" />
        <Cell label="Missed (False OFF)" value={fn} total={total} tone="false-off" />
        <span className="flex items-center font-mono text-[10px] tracking-wider text-slate-500 uppercase [writing-mode:vertical-rl] rotate-180">
          Actual OFF
        </span>
        <Cell label="False alarm (False ON)" value={fp} total={total} tone="false-on" />
        <Cell label="True OFF" value={tn} total={total} tone="good" />
      </div>
    </div>
  );
}

function MetricChips({ b }: { b: MethodBenchmark }) {
  const chips = [
    { label: "Accuracy", value: pct(b.overall.accuracy) },
    { label: "Precision", value: b.overall.precision.toFixed(3) },
    { label: "Recall", value: b.overall.recall.toFixed(3) },
    { label: "F1", value: b.overall.f1.toFixed(3) },
    { label: "Latency p50", value: `${b.latency.p50_ms.toFixed(1)} ms` },
  ];
  return (
    <div className="grid grid-cols-2 gap-2 sm:grid-cols-5">
      {chips.map((c) => (
        <div key={c.label} className="rounded-xl border border-white/5 bg-black/20 px-3 py-2">
          <p className="font-mono text-base font-semibold text-white">{c.value}</p>
          <p className="font-mono text-[9px] tracking-widest text-slate-500 uppercase">{c.label}</p>
        </div>
      ))}
    </div>
  );
}

export function MethodMetrics({ benchmark }: { benchmark: Sourced<BenchmarkReport> | null }) {
  const report = benchmark?.data;
  const measured = (report ? Object.entries(report.methods) : []) as [
    MethodId,
    MethodBenchmark,
  ][];
  const ranked = [...measured].sort((a, b) => b[1].overall.f1 - a[1].overall.f1);

  if (ranked.length === 0) return null;

  return (
    <div className="mt-10 grid gap-5 lg:grid-cols-2">
      {ranked.map(([id, b], i) => {
        const method = METHOD_BY_ID[id];
        return (
          <motion.div
            key={id}
            initial={{ opacity: 0, y: 20 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true, margin: "-60px" }}
            transition={{ delay: i * 0.05 }}
            className="glass relative overflow-hidden rounded-3xl p-6"
          >
            <div
              className="absolute -top-12 -right-12 h-32 w-32 rounded-full blur-3xl"
              style={{ backgroundColor: method.accent, opacity: 0.2 }}
            />
            <div className="mb-4 flex items-start justify-between gap-3">
              <div>
                <p
                  className="font-mono text-[10px] tracking-widest uppercase"
                  style={{ color: method.accent }}
                >
                  {method.family}
                </p>
                <h3 className="mt-1 text-xl font-bold text-white">{method.name}</h3>
              </div>
              <a
                href={`#/methods/${id}`}
                className="inline-flex shrink-0 items-center gap-1 font-mono text-[11px] transition hover:underline"
                style={{ color: method.accent }}
              >
                Details <ChevronRight size={13} />
              </a>
            </div>
            <ConfusionMatrix overall={b.overall} />
            <div className="mt-4">
              <MetricChips b={b} />
            </div>
          </motion.div>
        );
      })}
    </div>
  );
}
