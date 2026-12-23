// Web Worker of the static (server-less) build: runs the project's Python code with Pyodide.
//
// Messages from the page:  {kind: "run" | "stream", id, body}   and   {kind: "cancel", id}
// Messages to the page:    {type: "status", text}   {type: "ready"}   {type: "fatal", error}
//                          {type: "result", id, status, body}        (answer of "run")
//                          {type: "line", id, line} ... {type: "end", id}   (answer of "stream")

// This is a module worker (Pyodide 314 no longer runs in classic workers), so the page
// creates it with {type: "module"}.

const PYODIDE_URL = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
const PYTHON_PACKAGES = ["numpy", "scipy", "sympy", "pyyaml"];

const cancelled = new Set();

function status(text) {
  self.postMessage({ type: "status", text });
}

async function loadBridge() {
  status("Đang tải Python runtime (lần đầu khoảng 35 MB, các lần sau dùng cache)...");
  const { loadPyodide } = await import(PYODIDE_URL + "pyodide.mjs");
  const pyodide = await loadPyodide({ indexURL: PYODIDE_URL });
  status("Đang tải numpy / scipy / sympy...");
  await pyodide.loadPackage(PYTHON_PACKAGES);
  status("Đang nạp mã nguồn Factor Graph...");
  const response = await fetch("python_src.zip");
  if (!response.ok) throw new Error("Không tải được python_src.zip (HTTP " + response.status + ")");
  pyodide.unpackArchive(await response.arrayBuffer(), "zip");
  pyodide.runPython("import sys; sys.path.insert(0, '.')");
  return pyodide.pyimport("src.web.pyodide_bridge");
}

const bridgeReady = loadBridge();
bridgeReady.then(
  () => self.postMessage({ type: "ready" }),
  (err) => self.postMessage({ type: "fatal", error: String((err && err.message) || err) }),
);

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// Let queued messages (a "cancel", for instance) be handled, without the 4 ms minimum
// delay that nested setTimeout calls have.
function yieldToMessages() {
  return new Promise((resolve) => {
    const channel = new MessageChannel();
    channel.port1.onmessage = () => resolve();
    channel.port2.postMessage(null);
  });
}

async function handleRun(id, body) {
  const bridge = await bridgeReady;
  const answer = bridge.run(body);
  const [httpStatus, text] = answer.toJs();
  answer.destroy();
  self.postMessage({ type: "result", id, status: httpStatus, body: text });
}

// Same pacing as the local server: a chunk is sent when simulated time, scaled by the
// playback speed, catches up with the clock. A speed of 0 sends chunks as they are computed.
async function handleStream(id, body) {
  const bridge = await bridgeReady;
  let speed = 1.0;
  try {
    const requested = JSON.parse(body).playback_speed;
    if (typeof requested === "number") speed = requested;
  } catch (err) { /* the bridge reports the malformed body */ }

  const events = bridge.stream(body);
  const t0 = performance.now();
  try {
    while (!cancelled.has(id)) {
      const step = events.next();  // runs Python up to the next event
      if (step.done) break;
      const [simTime, line] = step.value.toJs();
      step.value.destroy();
      const waitMs = speed > 0 && simTime >= 0 ? (simTime / speed) * 1000 - (performance.now() - t0) : 0;
      if (waitMs > 0) await sleep(waitMs); else await yieldToMessages();
      if (cancelled.has(id)) break;
      self.postMessage({ type: "line", id, line });
    }
  } finally {
    events.destroy();
    cancelled.delete(id);
  }
  self.postMessage({ type: "end", id });
}

self.onmessage = (message) => {
  const { kind, id, body } = message.data;
  if (kind === "cancel") {
    cancelled.add(id);
    return;
  }
  const handler = kind === "stream" ? handleStream : handleRun;
  handler(id, body).catch((err) => {
    // Only reached when Pyodide itself failed; Python errors are already JSON answers.
    const error = String((err && err.message) || err);
    if (kind === "stream") {
      self.postMessage({ type: "line", id, line: JSON.stringify({ type: "error", error }) });
      self.postMessage({ type: "end", id });
    } else {
      self.postMessage({ type: "result", id, status: 500, body: JSON.stringify({ error }) });
    }
  });
};
