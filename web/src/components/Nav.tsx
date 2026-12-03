import { AnimatePresence, motion } from "framer-motion";
import { Menu, X } from "lucide-react";
import { useEffect, useState } from "react";
import { NAV_ITEMS, type PageId } from "../router";
import type { ResultSource } from "../types";
import { GitHubMark, GlowLed, SourcePill } from "./ui";

export function Nav({
  active,
  source,
  checking,
}: {
  active: PageId;
  source: ResultSource;
  checking: boolean;
}) {
  const [open, setOpen] = useState(false);

  // Close the mobile menu whenever the route changes.
  useEffect(() => {
    const close = () => setOpen(false);
    window.addEventListener("hashchange", close);
    return () => window.removeEventListener("hashchange", close);
  }, []);

  // Lock body scroll while the mobile menu is open.
  useEffect(() => {
    document.body.style.overflow = open ? "hidden" : "";
    return () => {
      document.body.style.overflow = "";
    };
  }, [open]);

  return (
    <header className="fixed inset-x-0 top-0 z-50">
      <nav className="glass mx-auto mt-3 flex max-w-7xl items-center justify-between rounded-2xl px-4 py-2.5 md:mx-8 xl:mx-auto">
        <a href="#/" className="flex items-center gap-3" aria-label="LED Vision Lab home">
          <GlowLed on size={18} />
          <span className="font-semibold tracking-tight text-white">
            LED Vision <span className="text-on">Lab</span>
          </span>
        </a>

        {/* Desktop menu */}
        <div className="hidden items-center gap-1 lg:flex">
          {NAV_ITEMS.map((item) => {
            const current = active === item.page;
            return (
              <a
                key={item.page}
                href={item.hash}
                aria-current={current ? "page" : undefined}
                className={`relative rounded-lg px-3 py-1.5 text-sm transition ${
                  current ? "text-white" : "text-slate-400 hover:bg-white/5 hover:text-white"
                }`}
              >
                {item.label}
                {current && (
                  <motion.span
                    layoutId="nav-active"
                    className="absolute inset-x-2 -bottom-0.5 h-0.5 rounded-full bg-on"
                    transition={{ type: "spring", stiffness: 500, damping: 40 }}
                  />
                )}
              </a>
            );
          })}
        </div>

        <div className="flex items-center gap-2 md:gap-3">
          <SourcePill source={source} checking={checking} />
          <a
            href="https://github.com/barak2rozenfeld/led-vision-lab"
            target="_blank"
            rel="noreferrer"
            aria-label="GitHub repository"
            className="hidden rounded-lg p-1.5 text-slate-400 transition hover:bg-white/5 hover:text-white sm:block"
          >
            <GitHubMark size={18} />
          </a>
          <button
            type="button"
            aria-label={open ? "Close menu" : "Open menu"}
            aria-expanded={open}
            onClick={() => setOpen((v) => !v)}
            className="rounded-lg p-1.5 text-slate-300 transition hover:bg-white/5 hover:text-white lg:hidden"
          >
            {open ? <X size={20} /> : <Menu size={20} />}
          </button>
        </div>
      </nav>

      {/* Mobile slide-in menu */}
      <AnimatePresence>
        {open && (
          <>
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              onClick={() => setOpen(false)}
              className="fixed inset-0 top-0 bg-ink-950/70 backdrop-blur-sm lg:hidden"
            />
            <motion.div
              initial={{ opacity: 0, y: -12 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -12 }}
              transition={{ duration: 0.2 }}
              className="glass absolute inset-x-4 top-20 overflow-hidden rounded-2xl p-2 lg:hidden"
            >
              {NAV_ITEMS.map((item) => {
                const current = active === item.page;
                return (
                  <a
                    key={item.page}
                    href={item.hash}
                    onClick={() => setOpen(false)}
                    aria-current={current ? "page" : undefined}
                    className={`flex items-center justify-between rounded-xl px-4 py-3 text-base transition ${
                      current
                        ? "bg-white/5 font-semibold text-white"
                        : "text-slate-300 hover:bg-white/5 hover:text-white"
                    }`}
                  >
                    {item.label}
                    {current && <span className="h-2 w-2 rounded-full bg-on" />}
                  </a>
                );
              })}
              <a
                href="https://github.com/barak2rozenfeld/led-vision-lab"
                target="_blank"
                rel="noreferrer"
                onClick={() => setOpen(false)}
                className="mt-1 flex items-center gap-2 rounded-xl px-4 py-3 text-base text-slate-300 transition hover:bg-white/5 hover:text-white"
              >
                <GitHubMark size={18} /> GitHub repository
              </a>
            </motion.div>
          </>
        )}
      </AnimatePresence>
    </header>
  );
}
