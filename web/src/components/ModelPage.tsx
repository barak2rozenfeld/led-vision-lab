import { motion } from "framer-motion";
import { ArrowLeft, Check, ChevronRight, Clock, Sparkles, X } from "lucide-react";
import { useEffect } from "react";
import { METHODS, METHOD_BY_ID } from "../data/methods";
import { MODEL_PAGES } from "../data/modelPages";
import { IMPLEMENTED_METHODS, USE_CASES } from "../data/useCases";
import type { Sourced } from "../hooks/useBackendData";
import type { BenchmarkReport, MethodId, MethodStatus } from "../types";
import { BlockDiagram } from "./UseCases";
import { ColabLink } from "./ui";
import { ModelDiagram } from "./ModelDiagram";

const STATUS_LABEL: Record<MethodStatus | "measured", string> = {
  measured: "Trained · benchmarked",
  ready: "Ready",
  not_trained: "Not trained yet",
  planned: "Planned",
};

function tint(accent: string, pct: number) {
  return `color-mix(in oklab, ${accent} ${pct}%, transparent)`;
}

/** Section wrapper used across the model page. */
function Block({
  eyebrow,
  title,
  children,
  accent,
}: {
  eyebrow: string;
  title: string;
  children: React.ReactNode;
  accent: string;
}) {
  return (
    <motion.section
      initial={{ opacity: 0, y: 20 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, margin: "-60px" }}
      transition={{ duration: 0.5 }}
      className="mt-12"
    >
      <p className="mb-2 font-mono text-[11px] tracking-[0.3em] uppercase" style={{ color: accent }}>
        {eyebrow}
      </p>
      <h2 className="mb-5 text-2xl font-bold tracking-tight text-white md:text-3xl">{title}</h2>
      {children}
    </motion.section>
  );
}

export function ModelPage({
  id,
  methodStatus,
  benchmark,
}: {
  id: MethodId;
  methodStatus: Partial<Record<MethodId, MethodStatus>> | null;
  benchmark: Sourced<BenchmarkReport> | null;
}) {
  useEffect(() => {
    window.scrollTo({ top: 0 });
  }, [id]);

  const method = METHOD_BY_ID[id];
  const content = MODEL_PAGES[id];
  const accent = method.accent;
  const measured = benchmark?.data.methods[id];
  const status: MethodStatus | "measured" = measured
    ? "measured"
    : (methodStatus?.[id] ?? (IMPLEMENTED_METHODS.has(id) ? "ready" : "planned"));
  const relatedCases = USE_CASES.filter((u) => u.model === id);
  const others = METHODS.filter((m) => m.id !== id);

  const stats = measured
    ? [
        { label: "Accuracy", value: `${(measured.overall.accuracy * 100).toFixed(1)}%` },
        { label: "F1 score", value: measured.overall.f1.toFixed(3) },
        { label: "Latency p50", value: `${measured.latency.p50_ms.toFixed(2)} ms` },
        { label: "False ON", value: String(measured.overall.false_on) },
      ]
    : [];

  return (
    <main className="relative mx-auto max-w-5xl px-5 pt-28 pb-24 md:px-8">
      {/* ambient accent glow */}
      <div
        className="pointer-events-none absolute -top-10 right-0 h-72 w-72 rounded-full blur-[120px]"
        style={{ backgroundColor: accent, opacity: 0.12 }}
      />

      <a
        href="#/methods"
        className="inline-flex items-center gap-1.5 font-mono text-xs text-slate-400 transition hover:text-white"
      >
        <ArrowLeft size={14} /> Back to methods
      </a>

      {/* header */}
      <motion.header
        initial={{ opacity: 0, y: 24 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5 }}
        className="mt-6"
      >
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-mono text-xs tracking-widest uppercase" style={{ color: accent }}>
            {method.family}
          </span>
          <span
            className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 font-mono text-[10px] ${
              status === "measured" ? "border-on/40 text-on" : "border-white/10 text-slate-400"
            }`}
          >
            {status === "planned" && <Clock size={11} />}
            {STATUS_LABEL[status]}
          </span>
        </div>
        <h1 className="mt-3 text-4xl font-bold tracking-tight text-white md:text-6xl">{method.name}</h1>
        <p className="mt-4 max-w-2xl text-lg text-slate-300">{content.tagline}</p>
        <div className="mt-6 flex flex-wrap items-center gap-3">
          {method.notebook && <ColabLink notebook={method.notebook} />}
          <a
            href="#/methods"
            className="inline-flex items-center gap-1.5 rounded-full border border-white/10 px-3 py-1 font-mono text-[11px] text-slate-300 transition hover:bg-white/5"
          >
            See it in the benchmark <ChevronRight size={13} />
          </a>
        </div>
      </motion.header>

      {/* measured results */}
      {stats.length > 0 && (
        <motion.div
          initial={{ opacity: 0, y: 16 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5, delay: 0.1 }}
          className="mt-8 grid grid-cols-2 gap-3 md:grid-cols-4"
        >
          {stats.map((s) => (
            <div key={s.label} className="glass rounded-2xl p-4">
              <p className="font-mono text-2xl font-semibold text-white">{s.value}</p>
              <p className="mt-1 font-mono text-[10px] tracking-widest text-slate-500 uppercase">{s.label}</p>
            </div>
          ))}
        </motion.div>
      )}

      {/* plain-words analogy */}
      <Block eyebrow="The idea in plain words" title={content.analogy.title} accent={accent}>
        <div
          className="flex gap-4 rounded-2xl border p-5"
          style={{ borderColor: tint(accent, 35), backgroundColor: tint(accent, 6) }}
        >
          <Sparkles size={20} className="mt-0.5 shrink-0" style={{ color: accent }} />
          <p className="text-slate-200">{content.analogy.body}</p>
        </div>
      </Block>

      {/* how it works + diagram */}
      <Block eyebrow="How it works" title="Step by step" accent={accent}>
        <div className="grid gap-6 md:grid-cols-[1.1fr_1fr] md:items-start">
          <ol className="space-y-3">
            {content.howItWorks.map((step, i) => (
              <li key={i} className="flex gap-3">
                <span
                  className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full font-mono text-xs font-semibold"
                  style={{ backgroundColor: tint(accent, 18), color: accent }}
                >
                  {i + 1}
                </span>
                <span className="text-slate-300">{step}</span>
              </li>
            ))}
          </ol>
          <div className="md:sticky md:top-28">
            <ModelDiagram id={id} accent={accent} />
            <p className="mt-2 text-center font-mono text-[10px] tracking-widest text-slate-600 uppercase">
              how {method.name.toLowerCase()} decides
            </p>
          </div>
        </div>
      </Block>

      {/* ML concept it teaches */}
      <Block eyebrow="The machine-learning concept" title={content.concept.heading} accent={accent}>
        <div className="space-y-4 text-slate-300">
          {content.concept.body.map((p) => (
            <p key={p.slice(0, 24)}>{p}</p>
          ))}
        </div>
        <div className="mt-6 rounded-2xl border border-white/5 bg-black/20 p-5">
          <p className="mb-3 font-mono text-[10px] tracking-widest text-slate-500 uppercase">Key terms</p>
          <dl className="grid gap-x-6 gap-y-3 sm:grid-cols-2">
            {content.concept.terms.map((t) => (
              <div key={t.term}>
                <dt className="font-mono text-sm font-semibold" style={{ color: accent }}>
                  {t.term}
                </dt>
                <dd className="mt-0.5 text-sm text-slate-400">{t.definition}</dd>
              </div>
            ))}
          </dl>
        </div>
      </Block>

      {/* strengths vs weaknesses */}
      <Block eyebrow="Trade-offs" title="Strengths and weaknesses" accent={accent}>
        <div className="grid gap-4 md:grid-cols-2">
          <div className="glass rounded-2xl p-5">
            <p className="mb-3 flex items-center gap-2 font-semibold text-on">
              <Check size={16} /> Strengths
            </p>
            <ul className="space-y-2">
              {content.strengths.map((s) => (
                <li key={s} className="flex gap-2 text-sm text-slate-300">
                  <Check size={15} className="mt-0.5 shrink-0 text-on" />
                  {s}
                </li>
              ))}
            </ul>
          </div>
          <div className="glass rounded-2xl p-5">
            <p className="mb-3 flex items-center gap-2 font-semibold text-off">
              <X size={16} /> Weaknesses
            </p>
            <ul className="space-y-2">
              {content.weaknesses.map((w) => (
                <li key={w} className="flex gap-2 text-sm text-slate-300">
                  <X size={15} className="mt-0.5 shrink-0 text-off" />
                  {w}
                </li>
              ))}
            </ul>
          </div>
        </div>
      </Block>

      {/* how we built it here */}
      <Block eyebrow="In this lab" title="How we built and measured it" accent={accent}>
        <ul className="space-y-2">
          {content.inThisLab.map((item) => (
            <li key={item} className="flex gap-3 text-slate-300">
              <span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full" style={{ backgroundColor: accent }} />
              {item}
            </li>
          ))}
        </ul>
      </Block>

      {/* best-fit use cases */}
      {relatedCases.length > 0 && (
        <Block
          eyebrow="Why it wins"
          title={`Best-fit scenarios for ${method.name}`}
          accent={accent}
        >
          <p className="mb-5 max-w-2xl text-slate-400">
            These are the real-world situations where this method is the right call — and why the other
            detectors fall short here.
          </p>
          <div className="grid gap-4 md:grid-cols-2">
            {relatedCases.map((uc) => (
              <div key={uc.id} className="glass flex flex-col rounded-2xl p-5">
                <h3 className="text-lg font-bold text-white">{uc.title}</h3>
                <p className="mt-1 text-xs text-slate-500 italic">Real example: {uc.example}</p>
                <p className="mt-3 flex-1 text-sm text-slate-300">
                  <span className="font-semibold text-white">Why {method.name}: </span>
                  {uc.why}
                </p>
                <div className="mt-4 rounded-xl border border-white/5 bg-black/20 p-3">
                  <BlockDiagram nodes={uc.diagram} accent={accent} />
                </div>
              </div>
            ))}
          </div>
        </Block>
      )}

      {/* jump to other models */}
      <Block eyebrow="Keep learning" title="Explore the other methods" accent={accent}>
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {others.map((m) => (
            <a
              key={m.id}
              href={`#/methods/${m.id}`}
              className="glass group flex items-center justify-between rounded-2xl p-4 transition hover:bg-white/5"
            >
              <div>
                <p className="font-mono text-[10px] tracking-widest uppercase" style={{ color: m.accent }}>
                  {m.family}
                </p>
                <p className="mt-1 font-semibold text-white">{m.name}</p>
              </div>
              <ChevronRight size={16} className="text-slate-600 transition group-hover:text-white" />
            </a>
          ))}
        </div>
      </Block>
    </main>
  );
}
