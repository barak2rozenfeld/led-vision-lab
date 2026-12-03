import { useEffect, useState } from "react";
import type { MethodId } from "./types";

const MODEL_IDS = new Set<MethodId>([
  "hsv",
  "template",
  "knn",
  "cnn",
  "yolo",
  "yolo_s",
]);

export type PageId = "home" | "use-cases" | "methods" | "dataset" | "api";

export type Route = { page: PageId } | { page: "method"; id: MethodId };

/** The top-level menu: one entry per page. */
export const NAV_ITEMS: { page: PageId; label: string; hash: string }[] = [
  { page: "home", label: "Home", hash: "#/" },
  { page: "use-cases", label: "Use Cases", hash: "#/use-cases" },
  { page: "methods", label: "Methods", hash: "#/methods" },
  { page: "dataset", label: "Dataset & Notebooks", hash: "#/dataset" },
  { page: "api", label: "API & MCP", hash: "#/api" },
];

/** Parse the location hash into a route. Unknown hashes (and bare anchors) fall back to Home. */
export function parseRoute(hash: string): Route {
  const path = hash.replace(/^#/, "");
  // Method deep-dive: /methods/<id> (and legacy /model/<id>).
  const match = path.match(/^\/(?:methods|model)\/([a-z_]+)$/);
  if (match && MODEL_IDS.has(match[1] as MethodId)) {
    return { page: "method", id: match[1] as MethodId };
  }
  if (path === "/use-cases") return { page: "use-cases" };
  if (path === "/methods") return { page: "methods" };
  if (path === "/dataset") return { page: "dataset" };
  if (path === "/api") return { page: "api" };
  return { page: "home" };
}

/** The menu item that should be highlighted for a given route. */
export function activePage(route: Route): PageId {
  return route.page === "method" ? "methods" : route.page;
}

/** Stable key that only changes when we actually switch page (used to scroll to top). */
export function routeKey(route: Route): string {
  return route.page === "method" ? `method:${route.id}` : route.page;
}

export function useRoute(): Route {
  const [route, setRoute] = useState<Route>(() => parseRoute(window.location.hash));
  useEffect(() => {
    const onChange = () => setRoute(parseRoute(window.location.hash));
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);
  return route;
}

/** Programmatic navigation that also works when the hash is already set. */
export function navigate(hash: string): void {
  if (window.location.hash === hash) {
    window.dispatchEvent(new HashChangeEvent("hashchange"));
  } else {
    window.location.hash = hash;
  }
}
