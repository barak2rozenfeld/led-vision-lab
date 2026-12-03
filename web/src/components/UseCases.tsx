import { motion } from "framer-motion";
import { ChevronRight, Clock } from "lucide-react";
import { METHOD_BY_ID } from "../data/methods";
import { IMPLEMENTED_METHODS, USE_CASES, type DiagramNode, type UseCase } from "../data/useCases";

const NODE_STYLES: Record<DiagramNode["kind"], string> = {
  input: "border-white/15 bg-white/[0.03] text-slate-300",
  process: "border-white/10 bg-white/[0.02] text-slate-400",
  model: "", // tinted with the method accent inline
  output: "border-white/10 bg-white/[0.02] text-slate-400",
  action: "border-on/30 bg-on/[0.06] text-on",
};

/** A left-to-right pipeline of labelled boxes joined by arrows; wraps to a column on small screens. */
export function BlockDiagram({ nodes, accent }: { nodes: DiagramNode[]; accent: string }) {
  return (
    <div className="flex flex-wrap items-stretch gap-1.5 md:items-center">
      {nodes.map((node, i) => (
        <div key={node.label} className="flex items-center gap-1.5">
          <div
            className={`rounded-lg border px-2.5 py-1.5 text-center font-mono text-[10px] leading-tight ${
              NODE_STYLES[node.kind]
            }`}
            style={
              node.kind === "model"
                ? {
                    borderColor: accent,
                    color: accent,
                    backgroundColor: `color-mix(in oklab, ${accent} 12%, transparent)`,
                  }
                : undefined
            }
          >
            {node.label}
          </div>
          {i < nodes.length - 1 && (
            <ChevronRight size={14} className="shrink-0 text-slate-600" aria-hidden="true" />
          )}
        </div>
      ))}
    </div>
  );
}

function UseCaseCard({ uc, index }: { uc: UseCase; index: number }) {
  const method = METHOD_BY_ID[uc.model];
  const planned = !IMPLEMENTED_METHODS.has(uc.model);
  return (
    <motion.article
      initial={{ opacity: 0, y: 20 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true }}
      transition={{ delay: (index % 2) * 0.08 }}
      whileHover={{ y: -4 }}
      className="glass relative flex flex-col overflow-hidden rounded-2xl"
    >
      <div className="relative aspect-[16/9] overflow-hidden">
        <img
          src={uc.image}
          alt={`${uc.title} — ${uc.example}`}
          loading="lazy"
          className="h-full w-full object-cover"
        />
        <div className="absolute inset-0 bg-gradient-to-t from-ink-950 via-ink-950/20 to-transparent" />
        <span className="absolute top-3 right-3 rounded-md bg-black/50 px-2 py-0.5 font-mono text-xs text-slate-300 backdrop-blur-sm">
          {String(index + 1).padStart(2, "0")}
        </span>
      </div>

      <div className="relative flex flex-1 flex-col p-5">
        <div
          className="absolute -top-10 -right-10 h-28 w-28 rounded-full blur-2xl"
          style={{ backgroundColor: method.accent, opacity: 0.22 }}
        />
        <h3 className="text-lg font-bold text-white">{uc.title}</h3>

      <div className="mt-3 flex flex-wrap items-center gap-2">
        <span
          className="inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 font-mono text-[11px]"
          style={{
            borderColor: `color-mix(in oklab, ${method.accent} 45%, transparent)`,
            color: method.accent,
          }}
        >
          <span className="h-1.5 w-1.5 rounded-full" style={{ backgroundColor: method.accent }} />
          {method.name}
        </span>
        <span className="font-mono text-[10px] tracking-widest text-slate-500 uppercase">
          {method.family}
        </span>
        {planned && (
          <span className="inline-flex items-center gap-1 rounded-full border border-white/10 px-2 py-0.5 font-mono text-[10px] text-slate-500">
            <Clock size={11} /> model planned
          </span>
        )}
      </div>

        <p className="mt-3 text-sm text-slate-400">{uc.context}</p>
        <p className="mt-2 text-xs text-slate-500 italic">Real example: {uc.example}</p>
        <p className="mt-3 flex-1 text-sm text-slate-300">
          <span className="font-semibold text-white">Why this model: </span>
          {uc.why}
        </p>

        <div className="mt-4 rounded-xl border border-white/5 bg-black/20 p-3">
          <p className="mb-2 font-mono text-[10px] tracking-widest text-slate-500 uppercase">
            Pipeline
          </p>
          <BlockDiagram nodes={uc.diagram} accent={method.accent} />
        </div>

        <a
          href={`#/methods/${uc.model}`}
          className="mt-4 inline-flex items-center gap-1 self-start font-mono text-[11px] text-slate-400 transition hover:text-white"
          style={{ color: method.accent }}
        >
          How {method.name} works
          <ChevronRight size={13} />
        </a>
      </div>
    </motion.article>
  );
}

export function UseCases() {
  return (
    <section id="usecases" className="relative mx-auto max-w-7xl scroll-mt-24 px-5 py-24 md:px-8">
      <motion.div
        initial={{ opacity: 0, y: 24 }}
        whileInView={{ opacity: 1, y: 0 }}
        viewport={{ once: true, margin: "-80px" }}
        transition={{ duration: 0.6, ease: "easeOut" }}
        className="mb-12 max-w-3xl"
      >
        <p className="mb-3 font-mono text-xs tracking-[0.3em] text-on uppercase">07 · Use Cases</p>
        <h2 className="text-3xl font-bold tracking-tight text-white md:text-5xl">
          Ten ways to read an LED <span className="text-amber">in the real world</span>
        </h2>
        <p className="mt-4 text-lg text-slate-400">
          There is no single best detector — the right one depends on the camera, the lighting and how many
          LEDs you need to find. Each scenario below pairs a real-world example with the method that fits it,
          a short rationale and a block diagram of the pipeline. Methods not yet implemented in the lab are
          marked as planned.
        </p>
      </motion.div>

      <div className="grid gap-4 md:grid-cols-2">
        {USE_CASES.map((uc, i) => (
          <UseCaseCard key={uc.id} uc={uc} index={i} />
        ))}
      </div>
    </section>
  );
}
