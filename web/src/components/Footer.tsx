import { BookOpen } from "lucide-react";
import { colabUrl, NOTEBOOKS, type NotebookId } from "../data/notebooks";
import { GitHubMark, GlowLed } from "./ui";

const NOTEBOOK_IDS = Object.keys(NOTEBOOKS) as NotebookId[];

export function Footer() {
  return (
    <footer className="border-t border-white/5">
      <div className="mx-auto max-w-7xl px-5 py-10 md:px-8">
        <div className="mb-8 flex flex-col gap-3 border-b border-white/5 pb-8">
          <p className="font-mono text-xs tracking-[0.3em] text-slate-500 uppercase">
            Run the notebooks on Google Colab
          </p>
          <div className="flex flex-wrap gap-2.5">
            {NOTEBOOK_IDS.map((id) => (
              <a
                key={id}
                href={colabUrl(id)}
                target="_blank"
                rel="noreferrer"
                title={`Open ${NOTEBOOKS[id].file} in Google Colab`}
                className="inline-flex items-center gap-2 rounded-full border border-amber/40 px-3.5 py-1.5 font-mono text-xs text-amber transition hover:bg-amber/10"
              >
                <BookOpen size={13} /> {NOTEBOOKS[id].title}
              </a>
            ))}
          </div>
        </div>
        <div className="flex flex-col items-center justify-between gap-4 text-sm text-slate-500 md:flex-row">
          <div className="flex items-center gap-3">
            <GlowLed on size={14} />
            <span>LED Vision Lab · applied-AI project by Barak Rozenfeld</span>
          </div>
          <p className="font-mono text-xs">Python · OpenCV · PyTorch · FastAPI · React</p>
          <a
            href="https://github.com/barak2rozenfeld/led-vision-lab"
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-2 hover:text-white"
          >
            <GitHubMark size={16} /> Source on GitHub
          </a>
        </div>
      </div>
    </footer>
  );
}
