import { motion } from "framer-motion";
import { Boxes, Server, Terminal } from "lucide-react";
import type { ReactNode } from "react";
import { Section } from "../components/ui";

const METHOD_COLORS: Record<string, string> = {
  GET: "border-on/40 bg-on/10 text-on",
  POST: "border-signal/40 bg-signal/10 text-signal",
};

function CodeBlock({ children }: { children: string }) {
  return (
    <pre className="overflow-x-auto rounded-xl border border-white/5 bg-black/40 p-4 font-mono text-[12px] leading-relaxed text-slate-300">
      <code>{children}</code>
    </pre>
  );
}

function Verb({ method }: { method: "GET" | "POST" }) {
  return (
    <span
      className={`rounded-md border px-2 py-0.5 font-mono text-[11px] font-semibold ${METHOD_COLORS[method]}`}
    >
      {method}
    </span>
  );
}

function Endpoint({
  method,
  path,
  title,
  children,
  request,
  response,
}: {
  method: "GET" | "POST";
  path: string;
  title: string;
  children: ReactNode;
  request?: string;
  response: string;
}) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 18 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, margin: "-60px" }}
      transition={{ duration: 0.4 }}
      className="glass rounded-3xl p-6"
    >
      <div className="flex flex-wrap items-center gap-3">
        <Verb method={method} />
        <code className="font-mono text-sm text-white">{path}</code>
      </div>
      <p className="mt-3 font-semibold text-white">{title}</p>
      <div className="mt-1 text-sm text-slate-400">{children}</div>
      {request && (
        <>
          <p className="mt-5 mb-2 font-mono text-[10px] tracking-widest text-slate-500 uppercase">
            Request
          </p>
          <CodeBlock>{request}</CodeBlock>
        </>
      )}
      <p className="mt-5 mb-2 font-mono text-[10px] tracking-widest text-slate-500 uppercase">
        Response
      </p>
      <CodeBlock>{response}</CodeBlock>
    </motion.div>
  );
}

function McpTool({
  name,
  signature,
  children,
  returns,
}: {
  name: string;
  signature: string;
  children: ReactNode;
  returns: string;
}) {
  return (
    <div className="glass rounded-2xl p-5">
      <div className="flex flex-wrap items-baseline gap-2">
        <code className="font-mono text-sm font-semibold text-amber">{name}</code>
        <code className="font-mono text-[12px] text-slate-400">{signature}</code>
      </div>
      <p className="mt-2 text-sm text-slate-400">{children}</p>
      <p className="mt-3 font-mono text-[11px] text-slate-500">
        returns <span className="text-slate-300">{returns}</span>
      </p>
    </div>
  );
}

export function ApiPage() {
  return (
    <main>
      <Section
        id="api"
        eyebrow="API"
        title={
          <>
            Call the detectors <span className="text-signal">from anywhere.</span>
          </>
        }
        subtitle="The exact same DetectionService powers two front-ends: a REST API (FastAPI) and an MCP server for AI agents. No computer-vision logic lives here — these are thin, validated entry points into the detectors."
      >
        {/* Base URL / transport */}
        <div className="mb-10 grid gap-4 md:grid-cols-2">
          <div className="glass flex items-start gap-3 rounded-2xl p-5">
            <Server size={18} className="mt-0.5 shrink-0 text-on" />
            <div>
              <p className="font-semibold text-white">REST base URL</p>
              <p className="mt-1 text-sm text-slate-400">
                All endpoints are versioned under <code className="font-mono text-slate-300">/api/v1</code>.
                Locally that is <code className="font-mono text-slate-300">http://localhost:8000/api/v1</code>;
                in production it is your deployed Space URL.
              </p>
            </div>
          </div>
          <div className="glass flex items-start gap-3 rounded-2xl p-5">
            <Terminal size={18} className="mt-0.5 shrink-0 text-amber" />
            <div>
              <p className="font-semibold text-white">Run the API locally</p>
              <p className="mt-1 text-sm text-slate-400">
                Start the FastAPI server with uvicorn, then hit the endpoints below.
              </p>
            </div>
          </div>
        </div>
        <div className="mb-12">
          <CodeBlock>
            {`uv run uvicorn led_vision.api.app:create_default_app --factory --port 8000`}
          </CodeBlock>
        </div>

        {/* REST endpoints */}
        <h3 className="mb-6 flex items-center gap-2 text-lg font-bold text-white">
          <Server size={18} className="text-on" /> REST endpoints
        </h3>
        <div className="grid gap-5">
          <Endpoint
            method="GET"
            path="/api/v1/health"
            title="Service health and which methods are ready"
            response={`{
  "status": "ok",
  "version": "0.1.0",
  "ready_methods": ["hsv", "template", "knn", "cnn", "yolo"]
}`}
          >
            A liveness probe. The web app polls this to decide between Live API and Demo mode.
          </Endpoint>

          <Endpoint
            method="GET"
            path="/api/v1/methods"
            title="List every method and its training status"
            response={`[
  { "id": "hsv",    "name": "HSV Threshold", "family": "Classical CV",
    "requires_training": false, "status": "ready" },
  { "id": "knn",    "name": "KNN Classifier", "family": "Traditional ML",
    "requires_training": true,  "status": "ready" },
  { "id": "yolo_s", "name": "YOLOv8-s", "family": "Deep Learning (fine-tuned)",
    "requires_training": true,  "status": "not_trained" }
]`}
          >
            Status is one of <code className="font-mono">ready</code>,{" "}
            <code className="font-mono">not_trained</code> or <code className="font-mono">planned</code>.
          </Endpoint>

          <Endpoint
            method="POST"
            path="/api/v1/detect"
            title="Detect ON / OFF with a single method"
            request={`curl -X POST http://localhost:8000/api/v1/detect \\
  -F "image=@board.png" \\
  -F "method=hsv"`}
            response={`{
  "state": "ON",
  "confidence": 0.92,
  "runtime_ms": 3.4,
  "method": "hsv",
  "bbox": { "x": 0.41, "y": 0.38, "width": 0.12, "height": 0.12 },
  "debug": { "score": 128.4, "threshold": 90.0 }
}`}
          >
            Multipart upload: an <code className="font-mono">image</code> (JPG/PNG/BMP/WebP) and an optional{" "}
            <code className="font-mono">method</code> (defaults to <code className="font-mono">hsv</code>).
            Errors: <code className="font-mono">415</code> bad type, <code className="font-mono">413</code> too
            large, <code className="font-mono">400</code> corrupt image, <code className="font-mono">404</code>{" "}
            unknown method, <code className="font-mono">503</code> method not trained.
          </Endpoint>

          <Endpoint
            method="POST"
            path="/api/v1/compare"
            title="Run every ready detector on one image"
            request={`curl -X POST http://localhost:8000/api/v1/compare \\
  -F "image=@board.png"`}
            response={`{
  "results": [
    { "state": "ON", "confidence": 0.92, "runtime_ms": 3.4, "method": "hsv" },
    { "state": "ON", "confidence": 0.88, "runtime_ms": 9.1, "method": "cnn" }
  ],
  "skipped": { "yolo_s": "not_trained" }
}`}
          >
            Returns one result per <em>ready</em> method, plus a <code className="font-mono">skipped</code> map
            explaining why the others did not run.
          </Endpoint>

          <Endpoint
            method="GET"
            path="/api/v1/dataset/stats"
            title="Committed synthetic-dataset statistics"
            response={`{ "dataset": "generated_20k", "scenes": 20000, "images": 40000, ... }`}
          >
            Served from the committed snapshot. Returns <code className="font-mono">404</code> until generated
            with <code className="font-mono">scripts/compute_dataset_stats.py</code>.
          </Endpoint>

          <Endpoint
            method="GET"
            path="/api/v1/benchmark"
            title="Committed benchmark report (all methods)"
            response={`{ "evaluated_images": 3000, "methods": { "knn": { "overall": { ... } } }, ... }`}
          >
            The same report that powers the Methods page. Returns <code className="font-mono">404</code> until
            generated with <code className="font-mono">scripts/run_benchmark.py</code>.
          </Endpoint>
        </div>

        {/* MCP */}
        <h3 className="mt-16 mb-3 flex items-center gap-2 text-lg font-bold text-white">
          <Boxes size={18} className="text-amber" /> MCP server (for AI agents)
        </h3>
        <p className="mb-6 max-w-3xl text-sm text-slate-400">
          The detectors are also exposed as{" "}
          <a
            href="https://modelcontextprotocol.io"
            target="_blank"
            rel="noreferrer"
            className="text-amber hover:underline"
          >
            Model Context Protocol
          </a>{" "}
          tools over stdio, so an agent (Cursor, Claude Desktop, …) can detect LEDs directly. It reuses the
          same <code className="font-mono">DetectionService</code> as the REST API.
        </p>

        <div className="mb-6 grid gap-2">
          <p className="font-mono text-[10px] tracking-widest text-slate-500 uppercase">Run the server</p>
          <CodeBlock>{`uv run --extra mcp led-vision-mcp`}</CodeBlock>
          <p className="mt-3 font-mono text-[10px] tracking-widest text-slate-500 uppercase">
            Register it (e.g. .cursor/mcp.json)
          </p>
          <CodeBlock>
            {`{
  "mcpServers": {
    "led-vision-lab": {
      "command": "uv",
      "args": ["run", "--extra", "mcp", "led-vision-mcp"]
    }
  }
}`}
          </CodeBlock>
        </div>

        <div className="grid gap-4 md:grid-cols-2">
          <McpTool name="list_methods" signature="()" returns="[{ id, name, family, status }]">
            List each method and its status (ready / not_trained / planned).
          </McpTool>
          <McpTool
            name="detect_led"
            signature='(image_path?, image_base64?, method="hsv")'
            returns="{ state, confidence, runtime_ms, method, bbox }"
          >
            Detect ON/OFF with one method. Pass the image as a local file path or base64.
          </McpTool>
          <McpTool
            name="compare_methods"
            signature="(image_path?, image_base64?)"
            returns="{ results, skipped }"
          >
            Run every ready detector and return each result plus the skipped methods.
          </McpTool>
          <McpTool name="dataset_stats" signature="()" returns="{ dataset, scenes, images, … }">
            Return the committed synthetic-dataset statistics report.
          </McpTool>
          <McpTool name="benchmark" signature="()" returns="{ evaluated_images, methods, … }">
            Return the committed benchmark report comparing all methods.
          </McpTool>
        </div>
      </Section>
    </main>
  );
}
