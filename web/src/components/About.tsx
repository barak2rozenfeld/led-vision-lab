import { motion } from "framer-motion";
import { Mail } from "lucide-react";
import { useState } from "react";
import { GitHubMark, Section } from "./ui";

function LinkedInMark({ size = 18 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
      <path d="M20.45 20.45h-3.56v-5.57c0-1.33-.03-3.04-1.85-3.04-1.85 0-2.14 1.45-2.14 2.94v5.67H9.35V9h3.41v1.56h.05c.48-.9 1.64-1.85 3.37-1.85 3.6 0 4.27 2.37 4.27 5.46v6.28zM5.34 7.43a2.07 2.07 0 1 1 0-4.14 2.07 2.07 0 0 1 0 4.14zM7.12 20.45H3.56V9h3.56v11.45zM22.22 0H1.77C.79 0 0 .77 0 1.73v20.54C0 23.23.79 24 1.77 24h20.45c.98 0 1.78-.77 1.78-1.73V1.73C24 .77 23.2 0 22.22 0z" />
    </svg>
  );
}

const PROFILE = {
  name: "Barak Rozenfeld",
  role: "Software & Systems Manager — Integration, Architecture & Applied AI",
  photo: "/me.jpg", // drop your photo at web/public/me.jpg
  initials: "BR",
  bio: [
    "I'm a software and systems manager with over a decade of experience — from wafer-production automation at Intel and mission-critical systems in the Air Force to leading system integration, architecture and cloud/AI solutions at JCI–Visonic. I like taking a small real-world annoyance and turning it into something I can actually measure. This project grew out of a question I kept running into around hardware testing: is that little indicator really on, and can a camera tell for sure?",
    "I'm also deepening the fundamentals through an AI Development Expert certification, so instead of just grabbing the fanciest model, I compare several methods side by side and let the results decide which one is really worth the extra complexity — the same way I'd weigh up a solution at work.",
  ],
  why: [
    "To go deep on computer vision, classical ML and deep learning by solving the same problem five different ways.",
    "To pair that with the engineering I care about: clean architecture, reproducible experiments, tests, CI and deployment.",
    "To build something that could grow from a learning project into a tool a test or field team actually uses.",
  ],
  skills: [
    "Python",
    "OpenCV",
    "PyTorch",
    "scikit-learn",
    "FastAPI",
    "React",
    "Git",
    "Docker",
    "Cursor",
    "Vercel",
  ],
  links: {
    github: "https://github.com/barak2rozenfeld/led-vision-lab",
    linkedin: "", // TODO: add your LinkedIn URL
    email: "barak2rozenfeld@gmail.com",
  },
};

function Avatar() {
  const [failed, setFailed] = useState(false);
  return (
    <div className="relative mx-auto h-44 w-44 shrink-0 md:mx-0">
      <div className="absolute inset-[-10px] rounded-full bg-on/20 blur-2xl" />
      <div className="relative h-44 w-44 overflow-hidden rounded-full border border-white/10 bg-ink-800">
        {!failed && PROFILE.photo ? (
          <img
            src={PROFILE.photo}
            alt={PROFILE.name}
            className="h-full w-full object-cover"
            onError={() => setFailed(true)}
          />
        ) : (
          <div className="flex h-full w-full items-center justify-center bg-gradient-to-br from-ink-700 to-ink-900 font-mono text-5xl font-bold text-on">
            {PROFILE.initials}
          </div>
        )}
      </div>
    </div>
  );
}

export function About() {
  const { links } = PROFILE;
  return (
    <Section
      id="about"
      eyebrow="About"
      title={
        <>
          The person <span className="text-on">behind the lab.</span>
        </>
      }
      subtitle="Who built LED Vision Lab, and why."
    >
      <motion.div
        initial={{ opacity: 0, y: 24 }}
        whileInView={{ opacity: 1, y: 0 }}
        viewport={{ once: true, margin: "-80px" }}
        transition={{ duration: 0.6 }}
        className="glass grid gap-8 rounded-3xl p-7 md:grid-cols-[auto_1fr] md:p-10"
      >
        {/* Left: photo + identity */}
        <div className="flex flex-col items-center gap-5 text-center md:w-56 md:items-start md:text-left">
          <Avatar />
          <div>
            <p className="text-2xl font-bold text-white">{PROFILE.name}</p>
            <p className="mt-1 text-sm text-slate-400">{PROFILE.role}</p>
            {links.email && (
              <a
                href={`mailto:${links.email}`}
                className="mt-2 inline-flex items-center gap-1.5 font-mono text-xs text-on transition hover:underline"
              >
                <Mail size={13} /> {links.email}
              </a>
            )}
          </div>
          <div className="flex gap-2">
            {links.github && (
              <a
                href={links.github}
                target="_blank"
                rel="noreferrer"
                aria-label="GitHub"
                className="glass rounded-xl p-2.5 text-slate-300 transition hover:bg-white/10 hover:text-white"
              >
                <GitHubMark size={18} />
              </a>
            )}
            {links.linkedin && (
              <a
                href={links.linkedin}
                target="_blank"
                rel="noreferrer"
                aria-label="LinkedIn"
                className="glass rounded-xl p-2.5 text-slate-300 transition hover:bg-white/10 hover:text-white"
              >
                <LinkedInMark size={18} />
              </a>
            )}
            {links.email && (
              <a
                href={`mailto:${links.email}`}
                aria-label="Email"
                className="glass rounded-xl p-2.5 text-slate-300 transition hover:bg-white/10 hover:text-white"
              >
                <Mail size={18} />
              </a>
            )}
          </div>
        </div>

        {/* Right: bio, why, skills */}
        <div>
          <div className="space-y-4 text-slate-300">
            {PROFILE.bio.map((p) => (
              <p key={p.slice(0, 24)}>{p}</p>
            ))}
          </div>

          <p className="mt-8 mb-3 font-mono text-[11px] tracking-[0.25em] text-on uppercase">
            Why I built it
          </p>
          <ul className="space-y-2">
            {PROFILE.why.map((w) => (
              <li key={w.slice(0, 24)} className="flex gap-3 text-slate-300">
                <span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-on" />
                <span>{w}</span>
              </li>
            ))}
          </ul>

          <p className="mt-8 mb-3 font-mono text-[11px] tracking-[0.25em] text-signal uppercase">
            Toolbelt
          </p>
          <div className="flex flex-wrap gap-2">
            {PROFILE.skills.map((s) => (
              <span
                key={s}
                className="rounded-full border border-white/8 bg-white/[0.03] px-3 py-1 font-mono text-xs text-slate-300"
              >
                {s}
              </span>
            ))}
          </div>
        </div>
      </motion.div>
    </Section>
  );
}
