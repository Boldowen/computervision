// Service worker for the live demo.
// 1) Cross-origin isolation: GitHub Pages cannot send COOP/COEP headers, but multi-threaded WebAssembly
//    (SharedArrayBuffer) needs them, so every response is re-served with the two headers.
// 2) Cache: the ONNX Runtime files from the CDN are kept in Cache Storage after the first load.
//    (The 26 MB model is cached by the page itself, see assets/cloak-demo.js, so its download can show progress.)
const CACHE = "cloak-ort-v2";
const CACHEABLE = (url) => url.includes("cdn.jsdelivr.net/npm/onnxruntime-web@");

self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => e.waitUntil((async () => {
  for (const k of await caches.keys()) if (k.startsWith("cloak-demo-") || (k.startsWith("cloak-ort-") && k !== CACHE)) await caches.delete(k);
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
      // store in the background: the page gets the response (streaming) immediately
      if (res.ok || res.type === "opaque") e.waitUntil(cache.put(r.url, res.clone()).catch(() => {}));
      return isolate(res);
    }
    return isolate(await fetch(r));
  })().catch((err) => { console.error(err); return fetch(r); }));
});
