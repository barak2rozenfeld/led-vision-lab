import type { MethodId } from "../types";
import type { NotebookId } from "./notebooks";

export interface MethodInfo {
  id: MethodId;
  name: string;
  family: string;
  training: boolean;
  phase: string;
  blurb: string;
  accent: string;
  notebook?: NotebookId;
}

export const METHODS: MethodInfo[] = [
  {
    id: "hsv",
    name: "HSV Threshold",
    family: "Classical CV",
    training: false,
    phase: "Baseline",
    blurb: "Brightness above the local background, a colour bonus and a glow check. No training.",
    accent: "#38bdf8",
    notebook: "hsv",
  },
  {
    id: "template",
    name: "Template Diff",
    family: "Classical CV",
    training: false,
    phase: "Baseline",
    blurb: "Matched filter against averaged ON/OFF reference images from the train split.",
    accent: "#a78bfa",
    notebook: "template",
  },
  {
    id: "knn",
    name: "KNN Classifier",
    family: "Traditional ML",
    training: true,
    phase: "ML",
    blurb: "Hand-crafted colour and brightness features with nearest neighbours.",
    accent: "#fbbf24",
    notebook: "knn",
  },
  {
    id: "cnn",
    name: "Small CNN",
    family: "Deep Learning",
    training: true,
    phase: "DL",
    blurb: "Compact convolutional classifier trained on the synthetic dataset.",
    accent: "#fb7185",
    notebook: "cnn",
  },
  {
    id: "yolo",
    name: "YOLOv8-nano",
    family: "Deep Learning (fine-tuned)",
    training: true,
    phase: "DL",
    blurb: "Pre-trained detector fine-tuned to localise LEDs and classify their state.",
    accent: "#34f5a0",
    notebook: "yolo",
  },
  {
    id: "yolo_s",
    name: "YOLOv8-s",
    family: "Deep Learning (fine-tuned)",
    training: true,
    phase: "DL",
    blurb: "A larger YOLO variant: usually more accurate than nano, at a higher runtime cost.",
    accent: "#22d3ee",
    notebook: "yolo",
  },
];

export const METHOD_BY_ID = Object.fromEntries(METHODS.map((m) => [m.id, m])) as Record<
  MethodId,
  MethodInfo
>;
