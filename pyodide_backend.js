// Page side of the static (server-less) build.
//
// index.html talks to the local server with fetch("/api/run") and fetch("/api/run_v2_stream").
// This script answers those two requests itself, with the same response format, by running
// the Python code in a Web Worker (pyodide_worker.js). index.html is used unchanged.
(() => {
  const worker = new Worker("pyodide_worker.js", { type: "module" });
  const nativeFetch = window.fetch.bind(window);
  const pending = new Map();  // request id -> callbacks of a request the worker has not finished
  let nextId = 1;
  let ready = false;
  let fatalError = null;

  const READY_TEXT = "Sẵn sàng (Python chạy ngay trong trình duyệt).";
  const V1_HINT = " (chạy trong trình duyệt, khoảng 1-3 phút)";

  function setStatus(text) {
    const element = document.getElementById("status");
    if (element) element.textContent = text;
  }

  worker.onmessage = (message) => {
    const data = message.data;
    if (data.type === "status") {
      setStatus(data.text);
    } else if (data.type === "ready") {
      ready = true;
      const waiting = [...pending.values()];
      setStatus(waiting.length ? waiting[waiting.length - 1].statusText : READY_TEXT);
    } else if (data.type === "fatal") {
      fatalError = "Không tải được Python runtime: " + data.error;
      setStatus("Lỗi: " + fatalError);
      for (const request of [...pending.values()]) request.fail(new Error(fatalError));
    } else {
      const request = pending.get(data.id);
      if (request) request[data.type](data);
    }
  };
  worker.onerror = (event) => {
    worker.onmessage({ data: { type: "fatal", error: event.message || "worker error" } });
  };

  function abortError() {
    return new DOMException("The operation was aborted.", "AbortError");
  }

  // The status text index.html wrote just before calling fetch; shown again once Python is loaded.
  function currentStatus(hint = "") {
    const element = document.getElementById("status");
    const text = (element ? element.textContent : "") + hint;
    if (ready && hint) setStatus(text);
    return text;
  }

  // POST /api/run -> one JSON response.
  function runOnce(init) {
    if (fatalError) return Promise.reject(new Error(fatalError));
    const id = nextId++;
    const isV1 = !/"version"\s*:\s*"v2"/.test(init.body);
    return new Promise((resolve, reject) => {
      pending.set(id, {
        statusText: currentStatus(isV1 ? V1_HINT : ""),
        result: (data) => {
          pending.delete(id);
          resolve(new Response(data.body, {
            status: data.status,
            headers: { "Content-Type": "application/json; charset=utf-8" },
          }));
        },
        fail: (err) => {
          pending.delete(id);
          reject(err);
        },
      });
      worker.postMessage({ kind: "run", id, body: init.body });
    });
  }

  // POST /api/run_v2_stream -> a streamed NDJSON response that the Stop button can abort.
  function runStream(init) {
    if (fatalError) return Promise.reject(new Error(fatalError));
    const signal = init.signal;
    if (signal && signal.aborted) return Promise.reject(abortError());

    const id = nextId++;
    const encoder = new TextEncoder();
    let controller;
    const stop = () => {
      if (!pending.delete(id)) return false;
      worker.postMessage({ kind: "cancel", id });
      return true;
    };
    const body = new ReadableStream({
      start(streamController) { controller = streamController; },
      cancel() { stop(); },
    });
    pending.set(id, {
      statusText: currentStatus(),
      line: (data) => controller.enqueue(encoder.encode(data.line + "\n")),
      end: () => {
        pending.delete(id);
        controller.close();
      },
      fail: (err) => {
        pending.delete(id);
        controller.error(err);
      },
    });
    if (signal) {
      signal.addEventListener("abort", () => {
        if (stop()) controller.error(abortError());
      }, { once: true });
    }
    worker.postMessage({ kind: "stream", id, body: init.body });
    return Promise.resolve(new Response(body, {
      status: 200,
      headers: { "Content-Type": "application/x-ndjson; charset=utf-8" },
    }));
  }

  window.fetch = (input, init = {}) => {
    const url = typeof input === "string" ? input : input.url;
    const path = new URL(url, window.location.href).pathname;
    if (path === "/api/run") return runOnce(init);
    if (path === "/api/run_v2_stream") return runStream(init);
    return nativeFetch(input, init);
  };
})();
