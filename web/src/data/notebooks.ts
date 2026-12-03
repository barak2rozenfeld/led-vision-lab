const COLAB_BASE =
  "https://colab.research.google.com/github/barak2rozenfeld/led-vision-lab/blob/master/notebooks";

export const NOTEBOOKS = {
  dataset: { file: "01_dataset.ipynb", title: "Dataset notebook" },
  hsv: { file: "02_hsv_baseline.ipynb", title: "HSV baseline notebook" },
  template: { file: "03_template.ipynb", title: "Template detector notebook" },
  knn: { file: "04_knn.ipynb", title: "KNN detector notebook" },
  cnn: { file: "05_cnn.ipynb", title: "Small CNN detector notebook" },
  yolo: { file: "06_yolo.ipynb", title: "YOLO detector notebook" },
} as const;

export type NotebookId = keyof typeof NOTEBOOKS;

export function colabUrl(id: NotebookId): string {
  return `${COLAB_BASE}/${NOTEBOOKS[id].file}`;
}
