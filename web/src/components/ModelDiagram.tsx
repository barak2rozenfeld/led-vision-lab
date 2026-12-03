import type { MethodId } from "../types";

/**
 * A tailored, hand-drawn-style SVG per model that illustrates its core mechanic:
 * HSV = a rule gate, Template = compare-to-references, KNN = neighbour vote,
 * CNN = a shrinking conv stack, YOLO = boxes on a grid.
 * All drawings are pure SVG so they stay crisp and need no image assets.
 */
export function ModelDiagram({ id, accent }: { id: MethodId; accent: string }) {
  const Diagram = DIAGRAMS[id];
  return (
    <div className="rounded-2xl border border-white/5 bg-black/20 p-4">
      <Diagram accent={accent} />
    </div>
  );
}

const faint = "#64748b";
const line = "#334155";

function HsvDiagram({ accent }: { accent: string }) {
  const rows = [
    { label: "Brightness", fill: 0.82, thr: 0.5 },
    { label: "Hue in range", fill: 0.74, thr: 0.45 },
    { label: "Glow halo", fill: 0.66, thr: 0.4 },
  ];
  return (
    <svg viewBox="0 0 460 200" className="h-auto w-full" role="img" aria-label="HSV rule-gate diagram">
      {rows.map((r, i) => {
        const y = 30 + i * 46;
        const x0 = 140;
        const w = 220;
        return (
          <g key={r.label}>
            <text x={0} y={y + 14} fontSize="13" fill="#cbd5e1" fontFamily="ui-monospace, monospace">
              {r.label}
            </text>
            <rect x={x0} y={y} width={w} height={18} rx={9} fill="#0b1118" stroke={line} />
            <rect x={x0} y={y} width={w * r.fill} height={18} rx={9} fill={accent} opacity={0.75} />
            <line x1={x0 + w * r.thr} y1={y - 6} x2={x0 + w * r.thr} y2={y + 24} stroke={faint} strokeDasharray="3 3" />
            <text x={x0 + w + 14} y={y + 14} fontSize="14" fill={accent}>
              ✓
            </text>
          </g>
        );
      })}
      <text x={140} y={196} fontSize="10" fill={faint} fontFamily="ui-monospace, monospace">
        dashed line = hand-tuned threshold · all three pass → ON
      </text>
    </svg>
  );
}

function TemplateDiagram({ accent }: { accent: string }) {
  return (
    <svg viewBox="0 0 460 200" className="h-auto w-full" role="img" aria-label="Template matching diagram">
      {/* ON reference */}
      <rect x={20} y={28} width={90} height={60} rx={10} fill="#0b1118" stroke={line} />
      <circle cx={65} cy={58} r={13} fill={accent} />
      <circle cx={65} cy={58} r={22} fill={accent} opacity={0.25} />
      <text x={65} y={104} fontSize="11" fill="#cbd5e1" textAnchor="middle" fontFamily="ui-monospace, monospace">
        ON template
      </text>
      {/* OFF reference */}
      <rect x={20} y={118} width={90} height={60} rx={10} fill="#0b1118" stroke={line} />
      <circle cx={65} cy={148} r={13} fill="#1f2937" stroke={line} />
      <text x={65} y={194} fontSize="11" fill={faint} textAnchor="middle" fontFamily="ui-monospace, monospace">
        OFF template
      </text>
      {/* new image */}
      <rect x={200} y={73} width={90} height={60} rx={10} fill="#0b1118" stroke={accent} />
      <circle cx={245} cy={103} r={13} fill={accent} opacity={0.85} />
      <text x={245} y={150} fontSize="11" fill="#cbd5e1" textAnchor="middle" fontFamily="ui-monospace, monospace">
        new image
      </text>
      {/* compare arrows */}
      <path d="M118 62 L196 96" stroke={faint} strokeWidth={1.5} fill="none" markerEnd="url(#arrow)" />
      <path d="M118 150 L196 110" stroke={faint} strokeWidth={1.5} fill="none" markerEnd="url(#arrow)" />
      {/* result */}
      <rect x={360} y={83} width={86} height={40} rx={10} fill={accent} opacity={0.14} stroke={accent} />
      <text x={403} y={108} fontSize="14" fill={accent} textAnchor="middle" fontFamily="ui-monospace, monospace">
        closer → ON
      </text>
      <path d="M296 103 L356 103" stroke={faint} strokeWidth={1.5} fill="none" markerEnd="url(#arrow)" />
      <ArrowHead />
    </svg>
  );
}

function KnnDiagram({ accent }: { accent: string }) {
  // A tiny 2-D feature plot: ON dots (accent), OFF dots (slate), a query star, its k neighbours circled.
  const on = [
    [150, 60],
    [185, 80],
    [205, 55],
    [170, 110],
    [225, 95],
  ];
  const off = [
    [70, 120],
    [95, 150],
    [60, 90],
    [110, 165],
    [130, 140],
  ];
  const q: [number, number] = [160, 120];
  const neighbours = [
    [150, 60],
    [170, 110],
    [130, 140],
  ];
  return (
    <svg viewBox="0 0 460 210" className="h-auto w-full" role="img" aria-label="KNN neighbour-vote diagram">
      {/* axes */}
      <line x1={40} y1={185} x2={300} y2={185} stroke={line} />
      <line x1={40} y1={30} x2={40} y2={185} stroke={line} />
      <text x={170} y={203} fontSize="10" fill={faint} textAnchor="middle" fontFamily="ui-monospace, monospace">
        feature 1
      </text>
      <text x={20} y={110} fontSize="10" fill={faint} textAnchor="middle" transform="rotate(-90 20 110)" fontFamily="ui-monospace, monospace">
        feature 2
      </text>
      {/* neighbour circle */}
      <circle cx={q[0]} cy={q[1]} r={62} fill={accent} opacity={0.07} stroke={accent} strokeDasharray="4 4" />
      {/* vote lines */}
      {neighbours.map(([x, y]) => (
        <line key={`${x}-${y}`} x1={q[0]} y1={q[1]} x2={x} y2={y} stroke={faint} strokeWidth={1} strokeDasharray="2 2" />
      ))}
      {off.map(([x, y]) => (
        <circle key={`off-${x}-${y}`} cx={x} cy={y} r={6} fill="#475569" />
      ))}
      {on.map(([x, y]) => (
        <circle key={`on-${x}-${y}`} cx={x} cy={y} r={6} fill={accent} />
      ))}
      {/* query star */}
      <text x={q[0]} y={q[1] + 6} fontSize="20" fill="#fff" textAnchor="middle">
        ★
      </text>
      {/* legend + verdict */}
      <circle cx={330} cy={50} r={6} fill={accent} />
      <text x={344} y={55} fontSize="12" fill="#cbd5e1">
        ON example
      </text>
      <circle cx={330} cy={78} r={6} fill="#475569" />
      <text x={344} y={83} fontSize="12" fill="#cbd5e1">
        OFF example
      </text>
      <text x={330} y={112} fontSize="18" fill="#fff">
        ★
      </text>
      <text x={344} y={117} fontSize="12" fill="#cbd5e1">
        new image
      </text>
      <rect x={322} y={138} width={124} height={40} rx={10} fill={accent} opacity={0.14} stroke={accent} />
      <text x={384} y={163} fontSize="12" fill={accent} textAnchor="middle" fontFamily="ui-monospace, monospace">
        3 of 3 → ON
      </text>
    </svg>
  );
}

function CnnDiagram({ accent }: { accent: string }) {
  // Shrinking spatial size, growing channel count, then GAP → 2-class head.
  const blocks = [
    { x: 30, size: 86, label: "input 64²" },
    { x: 140, size: 66, label: "conv 1" },
    { x: 232, size: 48, label: "conv 2" },
    { x: 308, size: 32, label: "conv 3" },
  ];
  return (
    <svg viewBox="0 0 460 200" className="h-auto w-full" role="img" aria-label="CNN convolution-stack diagram">
      {blocks.map((b, i) => {
        const cy = 90;
        const depth = 6 + i * 4;
        return (
          <g key={b.label}>
            {/* stacked slabs to suggest growing channels */}
            {[0, 1, 2].map((k) => (
              <rect
                key={k}
                x={b.x + k * depth * 0.5}
                y={cy - b.size / 2 - k * depth * 0.4}
                width={b.size}
                height={b.size}
                rx={6}
                fill="#0b1118"
                stroke={i === 0 ? line : accent}
                opacity={i === 0 ? 1 : 0.55 + k * 0.15}
              />
            ))}
            <text x={b.x + b.size / 2} y={cy + b.size / 2 + 26} fontSize="11" fill="#cbd5e1" textAnchor="middle" fontFamily="ui-monospace, monospace">
              {b.label}
            </text>
          </g>
        );
      })}
      {/* GAP + head */}
      <path d="M352 90 L384 90" stroke={faint} strokeWidth={1.5} fill="none" markerEnd="url(#arrow)" />
      <rect x={386} y={62} width={64} height={26} rx={6} fill={accent} opacity={0.18} stroke={accent} />
      <text x={418} y={79} fontSize="11" fill={accent} textAnchor="middle" fontFamily="ui-monospace, monospace">
        ON
      </text>
      <rect x={386} y={94} width={64} height={26} rx={6} fill="#0b1118" stroke={line} />
      <text x={418} y={111} fontSize="11" fill={faint} textAnchor="middle" fontFamily="ui-monospace, monospace">
        OFF
      </text>
      <text x={310} y={176} fontSize="10" fill={faint} textAnchor="middle" fontFamily="ui-monospace, monospace">
        GAP → softmax
      </text>
      <ArrowHead />
    </svg>
  );
}

function YoloDiagram({ accent }: { accent: string }) {
  const boxes = [
    { x: 70, y: 50, w: 34, h: 26, on: true },
    { x: 150, y: 90, w: 30, h: 24, on: false },
    { x: 220, y: 55, w: 32, h: 26, on: true },
    { x: 120, y: 140, w: 30, h: 22, on: true },
    { x: 250, y: 130, w: 30, h: 24, on: false },
  ];
  return (
    <svg viewBox="0 0 460 210" className="h-auto w-full" role="img" aria-label="YOLO detection-grid diagram">
      {/* image frame */}
      <rect x={40} y={24} width={300} height={168} rx={10} fill="#0b1118" stroke={line} />
      {/* grid */}
      {[1, 2, 3, 4].map((i) => (
        <line key={`v${i}`} x1={40 + i * 60} y1={24} x2={40 + i * 60} y2={192} stroke={line} opacity={0.4} />
      ))}
      {[1, 2].map((i) => (
        <line key={`h${i}`} x1={40} y1={24 + i * 56} x2={340} y2={24 + i * 56} stroke={line} opacity={0.4} />
      ))}
      {/* detections */}
      {boxes.map((b, i) => {
        const c = b.on ? accent : "#64748b";
        return (
          <g key={i}>
            <rect x={b.x} y={b.y} width={b.w} height={b.h} rx={4} fill="none" stroke={c} strokeWidth={2} />
            <circle cx={b.x + b.w / 2} cy={b.y + b.h / 2} r={4} fill={c} />
            <text x={b.x} y={b.y - 4} fontSize="9" fill={c} fontFamily="ui-monospace, monospace">
              {b.on ? "on" : "off"}
            </text>
          </g>
        );
      })}
      {/* output list */}
      <text x={360} y={44} fontSize="11" fill="#cbd5e1" fontFamily="ui-monospace, monospace">
        5 boxes
      </text>
      <text x={360} y={66} fontSize="11" fill={accent} fontFamily="ui-monospace, monospace">
        3 on
      </text>
      <text x={360} y={88} fontSize="11" fill={faint} fontFamily="ui-monospace, monospace">
        2 off
      </text>
      <text x={190} y={206} fontSize="10" fill={faint} textAnchor="middle" fontFamily="ui-monospace, monospace">
        one pass → a box + state per LED
      </text>
    </svg>
  );
}

/** Shared arrowhead marker; included once per SVG that needs it. */
function ArrowHead() {
  return (
    <defs>
      <marker id="arrow" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto" markerUnits="strokeWidth">
        <path d="M0 0 L6 3 L0 6 z" fill={faint} />
      </marker>
    </defs>
  );
}

const DIAGRAMS: Record<MethodId, (props: { accent: string }) => React.ReactElement> = {
  hsv: HsvDiagram,
  template: TemplateDiagram,
  knn: KnnDiagram,
  cnn: CnnDiagram,
  yolo: YoloDiagram,
  yolo_s: YoloDiagram,
};
