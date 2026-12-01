import { motion } from "framer-motion";
import {
  AlertTriangle,
  ArrowRight,
  Camera,
  CheckCircle2,
  CircuitBoard,
  Cpu,
  Eye,
  Gauge,
  Repeat,
  Scale,
  ScanLine,
  XCircle,
} from "lucide-react";
import { Fragment, type ReactNode } from "react";
import { GlowLed, Section } from "./ui";

interface FlowStep {
  icon: ReactNode;
  label: string;
  sub: string;
}

const FLOW: FlowStep[] = [
  { icon: <Cpu size={18} />, label: "Test system", sub: "sends a command" },
  { icon: <CircuitBoard size={18} />, label: "Device under test", sub: "should react" },
  { icon: <GlowLed on size={18} />, label: "LED turns on", sub: "the expected proof" },
  { icon: <Camera size={18} />, label: "Camera", sub: "captures a frame" },
  { icon: <ScanLine size={18} />, label: "Vision system", sub: "decides ON / OFF" },
];

interface Principle {
  icon: ReactNode;
  accent: string;
  title: string;
  body: string;
}

const PRINCIPLES: Principle[] = [
  {
    icon: <Scale size={20} />,
    accent: "#38bdf8",
    title: "Compare, don't assume",
    body: "Five detectors, one shared interface, one benchmark. Accuracy, speed, explainability and cost are measured side by side on the same held-out data — not argued.",
  },
  {
    icon: <Gauge size={20} />,
    accent: "#34f5a0",
    title: "Simplest that works",
    body: "Deep learning is never the default. The goal is the right engineering fit for each environment, and to find exactly when a classical CV threshold is already enough.",
  },
  {
    icon: <Repeat size={20} />,
    accent: "#fbbf24",
    title: "Reproducible by design",
    body: "Synthetic data and training are driven by config files and fixed seeds. Every number the platform shows carries its provenance — seed, commit and machine.",
  },
  {
    icon: <Eye size={20} />,
    accent: "#a78bfa",
    title: "Built to explain",
    body: "Each method exposes how it reached its verdict, so the platform can teach why one approach beats another instead of just printing a label.",
  },
];

const HAZARDS = [
  "Brightness & colour",
  "Size & position",
  "Camera angle & distance",
  "Ambient light & exposure",
  "Blur & sensor noise",
  "Glare & reflections",
  "Changing backgrounds",
  "Look-alike light sources",
];

export function Rationale() {
  return (
    <Section
      id="why"
      eyebrow="01 · Why this project"
      title={
        <>
          One tiny light. <span className="text-on">Pass or fail.</span>
        </>
      }
      subtitle="In hardware testing a lit or dark indicator is often the only visible proof that a board did what it was told. LED Vision Lab asks the simplest engineering question behind that check — and answers it with measurements, not opinions."
    >
      {/* The test loop */}
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        whileInView={{ opacity: 1, y: 0 }}
        viewport={{ once: true, margin: "-60px" }}
        transition={{ duration: 0.6 }}
        className="glass rounded-3xl p-6 md:p-8"
      >
        <p className="mb-6 font-mono text-[11px] tracking-[0.25em] text-slate-500 uppercase">
          The verification loop
        </p>
        <div className="flex flex-col items-stretch gap-3 lg:flex-row lg:items-center">
          {FLOW.map((step, i) => (
            <Fragment key={step.label}>
              <div className="flex flex-1 items-center gap-3 rounded-2xl border border-white/8 bg-white/[0.03] px-4 py-3 lg:flex-col lg:text-center">
                <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-white/5 text-on lg:mb-2">
                  {step.icon}
                </span>
                <span>
                  <span className="block text-sm font-semibold text-white">{step.label}</span>
                  <span className="block text-xs text-slate-500">{step.sub}</span>
                </span>
              </div>
              {i < FLOW.length - 1 && (
                <ArrowRight
                  size={18}
                  className="mx-auto shrink-0 rotate-90 text-slate-600 lg:rotate-0"
                />
              )}
            </Fragment>
          ))}
          <ArrowRight size={18} className="mx-auto shrink-0 rotate-90 text-slate-600 lg:rotate-0" />
          {/* Verdict */}
          <div className="flex flex-1 gap-3 lg:flex-col">
            <span className="flex flex-1 items-center justify-center gap-2 rounded-2xl border border-on/40 bg-on/10 px-4 py-3 text-sm font-semibold text-on">
              <CheckCircle2 size={16} /> PASS
            </span>
            <span className="flex flex-1 items-center justify-center gap-2 rounded-2xl border border-off/40 bg-off/10 px-4 py-3 text-sm font-semibold text-off">
              <XCircle size={16} /> FAIL
            </span>
          </div>
        </div>
      </motion.div>

      {/* Problem + challenge */}
      <div className="mt-6 grid gap-5 lg:grid-cols-2">
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          transition={{ duration: 0.6 }}
          className="glass rounded-3xl p-7"
        >
          <div className="mb-4 flex items-center gap-2 text-sm font-semibold text-white">
            <CircuitBoard size={18} className="text-signal" /> The problem
          </div>
          <p className="text-slate-400">
            Across integration, validation, manufacturing and automated test (ATE) lines, engineers
            constantly need to confirm visual indicators. Today that is usually a human watching a
            board, or a brittle script tuned to a single fixture. Both break the moment lighting, the
            camera or the board itself changes — and a missed indicator means a defective unit ships,
            or a good one is scrapped.
          </p>
        </motion.div>

        <motion.div
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          transition={{ duration: 0.6, delay: 0.1 }}
          className="glass rounded-3xl p-7"
        >
          <div className="mb-4 flex items-center gap-2 text-sm font-semibold text-white">
            <AlertTriangle size={18} className="text-amber" /> Why it's hard
          </div>
          <p className="text-slate-400">
            An LED looks trivial — until the camera moves. A dozen visual conditions push a detector
            toward the two expensive mistakes: calling an <span className="text-off">OFF</span> LED
            on, or an <span className="text-on">ON</span> LED off.
          </p>
          <div className="mt-4 flex flex-wrap gap-2">
            {HAZARDS.map((h) => (
              <span
                key={h}
                className="rounded-full border border-white/8 bg-white/[0.03] px-3 py-1 text-xs text-slate-300"
              >
                {h}
              </span>
            ))}
          </div>
        </motion.div>
      </div>

      {/* Research question */}
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        whileInView={{ opacity: 1, y: 0 }}
        viewport={{ once: true }}
        transition={{ duration: 0.6 }}
        className="glass relative mt-6 overflow-hidden rounded-3xl p-8 md:p-10"
      >
        <div className="absolute top-[-30%] left-[-5%] h-64 w-64 rounded-full bg-on/10 blur-[90px]" />
        <p className="relative mb-3 font-mono text-[11px] tracking-[0.25em] text-on uppercase">
          The core research question
        </p>
        <p className="relative max-w-4xl border-l-2 border-on/50 pl-5 text-xl leading-relaxed font-medium text-white md:text-2xl">
          What is the simplest, fastest and most reliable way to detect whether an LED is{" "}
          <span className="text-on">ON</span> or <span className="text-off">OFF</span> under varied
          visual conditions — and when is a simple computer-vision solution enough, versus when is
          machine learning or deep learning actually justified?
        </p>
      </motion.div>

      {/* Rationale / principles */}
      <div className="mt-6 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {PRINCIPLES.map((p, i) => (
          <motion.div
            key={p.title}
            initial={{ opacity: 0, y: 20 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            transition={{ duration: 0.5, delay: i * 0.08 }}
            whileHover={{ y: -4 }}
            className="glass relative overflow-hidden rounded-2xl p-6"
          >
            <div
              className="absolute -top-10 -right-10 h-24 w-24 rounded-full blur-2xl"
              style={{ backgroundColor: p.accent, opacity: 0.2 }}
            />
            <span
              className="flex h-11 w-11 items-center justify-center rounded-xl"
              style={{ backgroundColor: `${p.accent}1f`, color: p.accent }}
            >
              {p.icon}
            </span>
            <p className="mt-4 text-base font-bold text-white">{p.title}</p>
            <p className="mt-2 text-sm text-slate-400">{p.body}</p>
          </motion.div>
        ))}
      </div>
    </Section>
  );
}
