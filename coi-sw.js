// Cross-origin isolation service worker.
// GitHub Pages cannot send COOP/COEP headers, but multi-threaded WebAssembly (SharedArrayBuffer) needs them.
// This worker re-serves every response with the two headers so ONNX Runtime Web can use several CPU threads.
self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => e.waitUntil(self.clients.claim()));
self.addEventListener("fetch", (e) => {
  const r = e.request;
  if (r.cache === "only-if-cached" && r.mode !== "same-origin") return;
  e.respondWith(
    fetch(r).then((res) => {
      if (res.status === 0) return res;              // opaque response: pass through untouched
      const h = new Headers(res.headers);
      h.set("Cross-Origin-Embedder-Policy", "credentialless");
      h.set("Cross-Origin-Opener-Policy", "same-origin");
      return new Response(res.body, { status: res.status, statusText: res.statusText, headers: h });
    }).catch((err) => { console.error(err); return fetch(r); })
  );
});
