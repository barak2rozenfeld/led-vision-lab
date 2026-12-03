import type { MethodId } from "../types";

export type DiagramNodeKind = "input" | "process" | "model" | "output" | "action";

export interface DiagramNode {
  label: string;
  kind: DiagramNodeKind;
}

export interface UseCase {
  id: string;
  title: string;
  /** The real-world scenario in one or two sentences. */
  context: string;
  /** A concrete, recognisable real-world device this scenario maps to. */
  example: string;
  /** Illustrative photo served from web/public/usecases. */
  image: string;
  /** The detection method best suited to this scenario. */
  model: MethodId;
  /** Why that method fits — and where the others fall short. */
  why: string;
  /** Left-to-right pipeline shown as a block diagram. */
  diagram: DiagramNode[];
}

// Methods that actually exist in the lab today; the rest are recommended but still planned.
export const IMPLEMENTED_METHODS: ReadonlySet<MethodId> = new Set<MethodId>([
  "hsv",
  "template",
  "knn",
  "cnn",
  "yolo",
  "yolo_s",
]);

export const USE_CASES: UseCase[] = [
  {
    id: "eol-fixture",
    title: "End-of-line test fixture",
    context:
      "A single power LED on a product jig, photographed by a bolted-down camera under fixed lighting, checked on every unit leaving the line.",
    example: "like a bench-top in-circuit tester (Keysight / Teradyne)",
    image: "/usecases/uc-eol-fixture.jpg",
    model: "template",
    why: "The one scenario template matching is built for: the camera and region never move, so an averaged ON/OFF reference is reliable. It runs in a fraction of a millisecond, needs no training and no GPU — ideal for a high-throughput gate.",
    diagram: [
      { label: "Fixed camera", kind: "input" },
      { label: "Crop fixed ROI", kind: "process" },
      { label: "Template Diff", kind: "model" },
      { label: "ON / OFF", kind: "output" },
      { label: "Pass / Fail gate", kind: "action" },
    ],
  },
  {
    id: "status-light",
    title: "Red/green status indicator",
    context:
      "A device whose single LED means fault when red and healthy when green, read under controlled, repeatable lighting.",
    example: "like a Synology NAS or an APC UPS front panel",
    image: "/usecases/uc-status-light.jpg",
    model: "hsv",
    why: "Here the signal is literally the colour. A tuned hue/saturation/brightness rule reads it instantly, with zero training and a fully explainable decision — perfect when behaviour must be auditable.",
    diagram: [
      { label: "Camera frame", kind: "input" },
      { label: "Resize → HSV", kind: "process" },
      { label: "HSV Threshold", kind: "model" },
      { label: "ON / OFF + colour", kind: "output" },
      { label: "Status readout", kind: "action" },
    ],
  },
  {
    id: "stack-beacon",
    title: "Factory stack / tower light",
    context:
      "A red-amber-green beacon on a production machine that signals run, warning and stop states to the floor.",
    example: "like a Patlite or Banner signal tower",
    image: "/usecases/uc-stack-beacon.jpg",
    model: "hsv",
    why: "The lamps are large, saturated and well separated in hue, so classic colour thresholding is robust and easy to justify in a safety review. No learned model is needed to tell three distinct colours apart.",
    diagram: [
      { label: "Line camera", kind: "input" },
      { label: "Mask by hue", kind: "process" },
      { label: "HSV Threshold", kind: "model" },
      { label: "Active colour", kind: "output" },
      { label: "SCADA alert", kind: "action" },
    ],
  },
  {
    id: "edge-node",
    title: "Battery-powered edge node",
    context:
      "A tiny sensor node reads its own charge LED on MCU-class hardware with no GPU and a strict power budget.",
    example: "like an ESP32 or Raspberry Pi Pico board",
    image: "/usecases/uc-edge-node.jpg",
    model: "knn",
    why: "KNN learns from labelled examples yet runs with only feature math plus a nearest-neighbour lookup — no backprop and no accelerator — so it beats hand-tuned rules while still fitting a constrained device.",
    diagram: [
      { label: "On-board camera", kind: "input" },
      { label: "64² features", kind: "process" },
      { label: "KNN (k=15)", kind: "model" },
      { label: "ON / OFF", kind: "output" },
      { label: "Report charge", kind: "action" },
    ],
  },
  {
    id: "lab-bench",
    title: "Lab-bench indicator logging",
    context:
      "An engineer logs a prototype's indicator state over many runs, with only a few hundred hand-labelled crops available.",
    example: "like an Arduino or STM32 Nucleo on the bench",
    image: "/usecases/uc-lab-bench.jpg",
    model: "knn",
    why: "A small labelled set is enough to fit KNN well, and it is cheap to retrain the moment the device or indicator changes — no long training job, just re-index the new examples.",
    diagram: [
      { label: "Bench crop", kind: "input" },
      { label: "Feature vector", kind: "process" },
      { label: "KNN", kind: "model" },
      { label: "ON / OFF + conf", kind: "output" },
      { label: "Log to CSV", kind: "action" },
    ],
  },
  {
    id: "router-app",
    title: "Router / smart-home help app",
    context:
      "A consumer points their phone at a router or hub so an app can read the status LEDs — any angle, any lighting, any white balance.",
    example: "like a TP-Link Archer or Netgear Nighthawk",
    image: "/usecases/uc-router-app.jpg",
    model: "cnn",
    why: "Real-world variation — glare, blur, colour casts, odd angles — breaks hand-written rules and single references. A small CNN learns features that generalise across all of it, which is exactly what unconstrained phone photos demand.",
    diagram: [
      { label: "Phone photo", kind: "input" },
      { label: "Resize + normalise", kind: "process" },
      { label: "Small CNN", kind: "model" },
      { label: "ON / OFF + conf", kind: "output" },
      { label: "Guide the user", kind: "action" },
    ],
  },
  {
    id: "appliance-repair",
    title: "Appliance repair on glossy panels",
    context:
      "A technician checks indicator LEDs on a reflective, glossy control panel where overhead lights create bright hotspots.",
    example: "like a Bosch or Samsung washing-machine panel",
    image: "/usecases/uc-appliance-repair.jpg",
    model: "cnn",
    why: "Reflections look like lit LEDs to HSV and template matching, causing false positives. A CNN learns the difference between a genuinely lit LED and a mirror-like highlight, cutting those errors.",
    diagram: [
      { label: "Panel photo", kind: "input" },
      { label: "Resize + normalise", kind: "process" },
      { label: "Small CNN", kind: "model" },
      { label: "ON / OFF", kind: "output" },
      { label: "Fault verdict", kind: "action" },
    ],
  },
  {
    id: "automotive-dash",
    title: "Automotive dashboard check",
    context:
      "End-of-line verification that every dashboard tell-tale lights with the correct colour across many symbols.",
    example: "like a VW or Toyota instrument cluster",
    image: "/usecases/uc-automotive-dash.jpg",
    model: "cnn",
    why: "The tell-tales span many colours and shapes, so a learned classifier gives a robust per-symbol state read. If each symbol must also be located automatically, YOLO is the natural step up.",
    diagram: [
      { label: "Dash image", kind: "input" },
      { label: "Per-symbol crops", kind: "process" },
      { label: "Small CNN", kind: "model" },
      { label: "State per symbol", kind: "output" },
      { label: "End-of-line report", kind: "action" },
    ],
  },
  {
    id: "server-rack",
    title: "Server / network rack audit",
    context:
      "A single photo of a rack must find and read dozens of status LEDs scattered across many devices.",
    example: "like a Dell PowerEdge or Cisco Catalyst stack",
    image: "/usecases/uc-server-rack.jpg",
    model: "yolo",
    why: "This needs both where each LED is and what state it is in. YOLO detects and classifies every LED in one pass, returning a bounding box and state per light — something classification-only methods cannot do.",
    diagram: [
      { label: "Rack photo", kind: "input" },
      { label: "Full frame", kind: "process" },
      { label: "YOLOv8-nano", kind: "model" },
      { label: "N× bbox + state", kind: "output" },
      { label: "Inventory dashboard", kind: "action" },
    ],
  },
  {
    id: "led-display",
    title: "LED display health scan",
    context:
      "A large LED signage panel is scanned to find dead or stuck LEDs across a dense, variable grid.",
    example: "like a Samsung or Absen LED video wall",
    image: "/usecases/uc-led-display.jpg",
    model: "yolo",
    why: "With many LEDs at varying positions, localisation is essential — you need to know exactly which cells failed. YOLO returns a bounding box per LED, turning the scan into a spatial health map.",
    diagram: [
      { label: "Panel photo", kind: "input" },
      { label: "Full frame", kind: "process" },
      { label: "YOLOv8-nano", kind: "model" },
      { label: "Grid bbox + dead LEDs", kind: "output" },
      { label: "Health map", kind: "action" },
    ],
  },
];
