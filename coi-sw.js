// Service worker for the live demo.
// 1) Cross-origin isolation: GitHub Pages cannot send COOP/COEP headers, but multi-threaded WebAssembly
//    (SharedArrayBuffer) needs them, so every response is re-served with the two headers.
// 2) Cache: the U-Net model (26 MB) and ONNX Runtime files are kept in Cache Storage after the first load,
//    so the demo starts instantly next time and also works without internet.
const CACHE = "cloak-demo-v1";
const CACHEABLE = (url) => url.endsWith(".onnx") || url.includes("cdn.jsdelivr.net/npm/onnxruntime-web@");

self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => e.waitUntil((async () => {
  for (const k of await caches.keys()) if (k !== CACHE) await caches.delete(k);
  await self.clients.claim();
})()));

function isolate(res) {
  if (res.status === 0) return res;                  // opaque response: pass through untouched
  const h = new Headers(res.headers);
  h.set("Cross-Origin-Embedder-Policy", "credentialless");
  h.set("Cross-Origin-Opener-Policy", "same-origin");
  return new Response(res.body, { status: res.status, statusText: res.statusText, headers: h });
}

self.addEventListener("fetch", (e) => {
  const r = e.request;
  if (r.method !== "GET") return;
  if (r.cache === "only-if-cached" && r.mode !== "same-origin") return;
  e.respondWith((async () => {
    if (CACHEABLE(r.url)) {
      const cache = await caches.open(CACHE);
      const hit = await cache.match(r.url);
      if (hit) return isolate(hit);
      const res = await fetch(r);
      if (res.ok) await cache.put(r.url, res.clone());
      return isolate(res);
    }
    return isolate(await fetch(r));
  })().catch((err) => { console.error(err); return fetch(r); }));
});
