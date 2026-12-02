import { motion } from "framer-motion";
import { BookOpen, Clock } from "lucide-react";
import { METHODS } from "../data/methods";
import { NOTEBOOKS, colabUrl, type NotebookId } from "../data/notebooks";
import { Section } from "./ui";

type NotebookCard = {
  name: string;
  family: string;
  blurb: string;
  accent: string;
  notebook?: NotebookId;
};

// The dataset pipeline plus every detection method, each mapped to its own notebook.
const CARDS: NotebookCard[] = [
  {
    name: "Synthetic Dataset",
    family: "Data pipeline",
    blurb:
      "20,000 procedurally generated LED scenes with full metadata, reproducible from a single seed.",
    accent: "#22d3ee",
    notebook: "dataset",
  },
  ...METHODS.map((m) => ({
    name: m.name,
    family: m.family,
    blurb: m.blurb,
    accent: m.accent,
    notebook: m.notebook,
  })),
];

export function Notebooks() {
  return (
    <Section
      id="notebooks"
      eyebrow="06 · Notebooks"
      title={
        <>
          Open every method <span className="text-amber">in Google Colab</span>
        </>
      }
      subtitle="One notebook per topic. Each clones the repository, regenerates the dataset from its seed and reproduces that method end to end on free Colab hardware — no setup, no image uploads. Methods still in progress are marked below."
    >
      <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
        {CARDS.map((c, i) => (
          <motion.div
            key={c.name}
            initial={{ opacity: 0, y: 20 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            transition={{ delay: i * 0.06 }}
            whileHover={{ y: -4 }}
            className={`glass relative flex flex-col overflow-hidden rounded-2xl p-5 ${
              c.notebook ? "" : "opacity-70"
            }`}
          >
            <div
              className="absolute -top-10 -right-10 h-28 w-28 rounded-full blur-2xl"
              style={{ backgroundColor: c.accent, opacity: 0.25 }}
            />
            <p className="font-mono text-[10px] tracking-widest uppercase" style={{ color: c.accent }}>
              {c.family}
            </p>
            <p className="mt-2 text-lg font-bold text-white">{c.name}</p>
            <p className="mt-2 mb-4 flex-1 text-sm text-slate-400">{c.blurb}</p>
            {c.notebook ? (
              <div className="flex flex-col gap-2">
                <a
                  href={colabUrl(c.notebook)}
                  target="_blank"
                  rel="noreferrer"
                  title={`Open ${NOTEBOOKS[c.notebook].file} in Google Colab`}
                  className="inline-flex w-fit items-center gap-2 rounded-full border border-amber/40 px-3.5 py-1.5 font-mono text-xs text-amber transition hover:bg-amber/10"
                >
                  <BookOpen size={13} /> Open in Colab
                </a>
                <span className="font-mono text-[10px] text-slate-500">
                  notebooks/{NOTEBOOKS[c.notebook].file}
                </span>
              </div>
            ) : (
              <span className="inline-flex w-fit items-center gap-1.5 rounded-full border border-white/10 px-3 py-1 font-mono text-[10px] text-slate-500">
                <Clock size={12} /> Notebook coming soon
              </span>
            )}
          </motion.div>
        ))}
      </div>
    </Section>
  );
}
