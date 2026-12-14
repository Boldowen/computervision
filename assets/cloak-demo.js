// Live invisibility-cloak demo in the browser (port of labs/lab4/demo/invisibility_cloak.py).
// Everything runs locally: webcam frames never leave the browser. U-Net runs with ONNX Runtime Web
// (WebGPU when available, otherwise WebAssembly).
(function () {
  const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.js";
  const MODEL_URL = "labs/lab4/outputs/cloak_unet.onnx";
  const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
  const INFER_W = 384;          // model input width with WebGPU (same default as the Python demo)
  const MAX_W = 960;            // display / compositing width
  const BG_FRAMES = 20, BG_WAIT = 3;

  const root = document.getElementById("live-demo");
  if (!root) return;
  const $ = (s) => root.querySelector(s);
  const out = $("#cd-canvas"), octx = out.getContext("2d");
  const statusEl = $("#cd-status"), fpsEl = $("#cd-fps"), epEl = $("#cd-ep");
  const btnStart = $("#cd-start"), btnBg = $("#cd-bg"), btnView = $("#cd-view"), btnMethod = $("#cd-method"), btnEdge = $("#cd-edge"), thrIn = $("#cd-thr"), thrVal = $("#cd-thr-val");

  const video = document.createElement("video");
  video.playsInline = true; video.muted = true;
  const mk = () => document.createElement("canvas");
  const small = mk(), sctx = small.getContext("2d", { willReadFrequently: true });
  const maskC = mk(), mctx = maskC.getContext("2d");
  const alphaC = mk(), actx = alphaC.getContext("2d");
  const tmp = mk(), tctx = tmp.getContext("2d");
  const bgC = mk(), bctx = bgC.getContext("2d", { willReadFrequently: true });
  const grab = mk(), gctx = grab.getContext("2d", { willReadFrequently: true });

  let ort = null, session = null, inputName = null, ep = "";
  let stream = null, running = false, hasBg = false, busy = false;
  let W = 0, H = 0, IW = INFER_W, IH = 0, IHP = 0;
  let prob = null, view = 0, useHsv = false, edgeOn = true, thr = 0.65;
  let fps = 0, last = 0;

  const setStatus = (t) => { statusEl.textContent = t; };

  function loadScript(src) {
    return new Promise((res, rej) => {
      const s = document.createElement("script");
      s.src = src; s.onload = res; s.onerror = () => rej(new Error("script load failed: " + src));
      document.head.appendChild(s);
    });
  }

  const MODEL_CACHE = "cloak-model-v1";
  async function fetchWithProgress(url, cb) {
    // cached copy from an earlier visit: instant start, works offline
    const cache = self.caches ? await caches.open(MODEL_CACHE).catch(() => null) : null;
    const hit = cache && (await cache.match(url));
    if (hit) { const b = await hit.arrayBuffer(); cb(b.byteLength, b.byteLength); return b; }
    let lastErr;
    for (let attempt = 1; attempt <= 3; attempt++) {
      try {
        const buf = await download(url, cb);
        if (cache) await cache.put(url, new Response(buf.slice(0), { headers: { "Content-Type": "application/octet-stream" } })).catch(() => {});
        return buf;
      } catch (e) { lastErr = e; setStatus(`Татах үед алдаа гарлаа, дахин оролдож байна (${attempt}/3)…`); await sleep(1500); }
    }
    throw lastErr;
  }

  async function download(url, cb) {
    cb(0, 26501191);
    const res = await fetch(url);
    if (!res.ok) throw new Error(`загвар татаж чадсангүй (HTTP ${res.status})`);
    const total = +res.headers.get("content-length") || 26501191;
    if (!res.body) return res.arrayBuffer();
    const reader = res.body.getReader(), parts = [];
    let got = 0, lastT = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value); got += value.length;
      if (performance.now() - lastT > 200) { cb(got, total); lastT = performance.now(); }
    }
    const out = new Uint8Array(got); let o = 0;
    for (const p of parts) { out.set(p, o); o += p.length; }
    return out.buffer;
  }

  async function loadModel() {
    if (session) return;
    setStatus("ONNX Runtime ачаалж байна…");
    if (!window.ort) await loadScript(ORT_URL);
    ort = window.ort;
    ort.env.wasm.wasmPaths = ORT_URL.replace(/[^/]+$/, "");
    // threads need cross-origin isolation (provided by coi-sw.js); 4 threads were fastest on the laptop
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 4) : 1;
    const buf = await fetchWithProgress(MODEL_URL, (got, total) =>
      setStatus(`U-Net загварыг ачаалж байна: ${(got / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(1)} MB` +
                (total ? ` (${Math.round((100 * got) / total)}%)` : "") + ". Дараагийн удаа cache-ээс шууд ачаална."));
    const eps = navigator.gpu ? ["webgpu", "wasm"] : ["wasm"];
    for (const e of eps) {
      try {
        session = await ort.InferenceSession.create(buf, { executionProviders: [e], graphOptimizationLevel: "all" });
        // warm-up run also proves the provider can execute this graph
        inputName = session.inputNames[0];
        const z = new ort.Tensor("float32", new Float32Array(3 * 224 * 384), [1, 3, 224, 384]);
        await session.run({ [inputName]: z });
        ep = e; break;
      } catch (err) { console.warn("EP failed:", e, err); session = null; }
    }
    if (!session) throw new Error("ONNX Runtime-ийг эхлүүлж чадсангүй");
    epEl.textContent = ep === "webgpu" ? "WebGPU" : `WebAssembly (CPU, ${ort.env.wasm.numThreads} thread)`;
  }

  function sizeCanvases() {
    const vw = video.videoWidth, vh = video.videoHeight;
    const s = Math.min(1, MAX_W / vw);
    W = Math.round(vw * s); H = Math.round(vh * s);
    IW = ep === "webgpu" ? INFER_W : 320;   // smaller input on CPU-only WASM
    IH = Math.round(vh * IW / vw); IHP = Math.ceil(IH / 32) * 32;
    out.width = W; out.height = H; tmp.width = W; tmp.height = H; alphaC.width = W; alphaC.height = H;
    bgC.width = W; bgC.height = H; grab.width = W; grab.height = H;
    small.width = IW; small.height = IHP; maskC.width = IW; maskC.height = IH;
    prob = null;
  }

  async function start() {
    btnStart.disabled = true;
    try {
      await loadModel();
      setStatus("Камер асааж байна… (browser зөвшөөрөл асууна)");
      stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
      video.srcObject = stream; await video.play();
      await new Promise((r) => (video.videoWidth ? r() : video.addEventListener("loadedmetadata", r, { once: true })));
      sizeCanvases();
      running = true;
      [btnBg, btnView, btnMethod, btnEdge, thrIn].forEach((b) => (b.disabled = false));
      btnStart.textContent = "Камер унтраах"; btnStart.disabled = false;
      btnStart.onclick = stop;
      await captureBackground();
      loop();
    } catch (err) {
      console.error(err);
      setStatus("Алдаа: " + (err.name === "NotAllowedError" ? "камерын зөвшөөрөл өгөөгүй" : err.message));
      btnStart.disabled = false;
    }
  }

  function stop() {
    running = false; hasBg = false;
    if (stream) stream.getTracks().forEach((t) => t.stop());
    stream = null;
    [btnBg, btnView, btnMethod, btnEdge, thrIn].forEach((b) => (b.disabled = true));
    btnStart.textContent = "Камер асаах"; btnStart.onclick = start;
    setStatus("Камер унтарсан.");
  }

  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  function banner(text, color) {
    octx.drawImage(video, 0, 0, W, H);
    octx.fillStyle = "rgba(0,0,0,.65)"; octx.fillRect(0, 0, W, 54);
    octx.fillStyle = color; octx.font = "600 24px system-ui, sans-serif"; octx.fillText(text, 16, 36);
  }

  async function captureBackground() {
    hasBg = false; busy = true;
    const t0 = performance.now();
    while (performance.now() - t0 < BG_WAIT * 1000 && running) {
      banner(`Кадраас гараарай: дэвсгэр ${(BG_WAIT - (performance.now() - t0) / 1000).toFixed(1)} с-ийн дараа`, "#ffc83d");
      setStatus("Нөмрөгтэй хүн кадраас гарч, камерыг хөдөлгөхгүй байна уу.");
      await sleep(50);
    }
    const frames = [];
    for (let k = 0; k < BG_FRAMES && running; k++) {
      gctx.drawImage(video, 0, 0, W, H);
      frames.push(gctx.getImageData(0, 0, W, H).data);
      banner(`Дэвсгэр авч байна ${k + 1}/${BG_FRAMES}`, "#ff5a5a");
      await sleep(40);
    }
    if (!frames.length) { busy = false; return; }
    // per-pixel median (robust to noise and anything that briefly passes by)
    const n = frames.length, res = new ImageData(W, H), d = res.data, vals = new Uint8Array(n), mid = n >> 1;
    for (let i = 0; i < d.length; i += 4) {
      for (let c = 0; c < 3; c++) {
        for (let k = 0; k < n; k++) vals[k] = frames[k][i + c];
        vals.sort(); d[i + c] = vals[mid];
      }
      d[i + 3] = 255;
    }
    bctx.putImageData(res, 0, 0);
    hasBg = true; busy = false; prob = null;
    setStatus("Бэлэн. Ногоон нөмрөгөө бариад кадрт ороорой.");
  }

  // ---- mask helpers (operate at model resolution IW x IH) -------------------------------------
  function dilate(m, r) { return morph(m, r, true); }
  function erode(m, r) { return morph(m, r, false); }
  function morph(m, r, isMax) {           // separable square max/min filter
    if (r <= 0) return m;
    const w = IW, h = IH, a = new Uint8Array(m.length), b = new Uint8Array(m.length);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let v = isMax ? 0 : 1;
      for (let k = Math.max(0, x - r); k <= Math.min(w - 1, x + r); k++) { const q = m[y * w + k]; if (isMax ? q : !q) { v = isMax ? 1 : 0; break; } }
      a[y * w + x] = v;
    }
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let v = isMax ? 0 : 1;
      for (let k = Math.max(0, y - r); k <= Math.min(h - 1, y + r); k++) { const q = a[k * w + x]; if (isMax ? q : !q) { v = isMax ? 1 : 0; break; } }
      b[y * w + x] = v;
    }
    return b;
  }
  function isGreen(r, g, b) {             // OpenCV HSV: H 38–92 (of 180), S >= 70, V >= 20
    const mx = Math.max(r, g, b), mn = Math.min(r, g, b), v = mx, s = mx ? (255 * (mx - mn)) / mx : 0;
    if (v < 20 || s < 70 || mx === mn) return false;
    let h;
    if (mx === r) h = (60 * (g - b)) / (mx - mn); else if (mx === g) h = 120 + (60 * (b - r)) / (mx - mn); else h = 240 + (60 * (r - g)) / (mx - mn);
    if (h < 0) h += 360;
    h /= 2;
    return h >= 38 && h <= 92;
  }

  async function predict(px) {
    const n = IW * IHP, x = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) {
      x[i] = (px[4 * i] / 255 - MEAN[0]) / STD[0];
      x[n + i] = (px[4 * i + 1] / 255 - MEAN[1]) / STD[1];
      x[2 * n + i] = (px[4 * i + 2] / 255 - MEAN[2]) / STD[2];
    }
    const r = await session.run({ [inputName]: new ort.Tensor("float32", x, [1, 3, IHP, IW]) });
    const lg = r[session.outputNames[0]].data;
    const p = new Float32Array(IW * IH);
    for (let i = 0; i < p.length; i++) p[i] = 1 / (1 + Math.exp(-lg[i]));
    return p;
  }

  async function frame() {
    // freeze ONE frame: the model and the compositing use the same pixels (no lag between mask and image)
    gctx.drawImage(video, 0, 0, W, H);
    // small frame for the model (edge padding to a multiple of 32)
    sctx.drawImage(grab, 0, 0, IW, IH);
    if (IHP > IH) sctx.drawImage(small, 0, IH - 1, IW, 1, 0, IH, IW, IHP - IH);
    const px = sctx.getImageData(0, 0, IW, IHP).data;

    let p;
    if (useHsv) {
      p = new Float32Array(IW * IH);
      for (let i = 0; i < p.length; i++) p[i] = isGreen(px[4 * i], px[4 * i + 1], px[4 * i + 2]) ? 1 : 0;
    } else {
      p = await predict(px);
    }
    if (!prob || prob.length !== p.length) prob = p;
    else for (let i = 0; i < p.length; i++) prob[i] = 0.6 * p[i] + 0.4 * prob[i];   // EMA

    let m = new Uint8Array(IW * IH);
    for (let i = 0; i < m.length; i++) m[i] = prob[i] >= thr ? 1 : 0;
    m = dilate(erode(m, 1), 1);          // open
    m = erode(dilate(m, 1), 1);          // close
    if (edgeOn && !useHsv) {             // edge recovery: green pixels in a thin band around the U-Net mask
      const band = dilate(m, Math.round(IW * 0.015));
      for (let i = 0; i < m.length; i++) if (band[i] && !m[i] && isGreen(px[4 * i], px[4 * i + 1], px[4 * i + 2])) m[i] = 1;
    }
    m = dilate(m, Math.max(1, Math.round(IW * 0.006)));   // grow slightly

    const md = mctx.createImageData(IW, IH);
    for (let i = 0; i < m.length; i++) { md.data[4 * i] = md.data[4 * i + 1] = md.data[4 * i + 2] = 255; md.data[4 * i + 3] = m[i] ? 255 : 0; }
    mctx.putImageData(md, 0, 0);

    // alpha at display size, feathered OUTWARD only (sharp copy drawn over the blurred one)
    actx.clearRect(0, 0, W, H);
    actx.filter = `blur(${Math.max(2, W / 120)}px)`; actx.drawImage(maskC, 0, 0, W, H);
    actx.filter = "none"; actx.drawImage(maskC, 0, 0, W, H);

    // effect = frame, then background where alpha
    tctx.globalCompositeOperation = "source-over"; tctx.clearRect(0, 0, W, H);
    if (view === 1) { tctx.fillStyle = "rgba(255,0,255,.6)"; tctx.fillRect(0, 0, W, H); }
    else tctx.drawImage(bgC, 0, 0);
    tctx.globalCompositeOperation = "destination-in"; tctx.drawImage(alphaC, 0, 0);
    tctx.globalCompositeOperation = "source-over";

    if (view === 2) {
      octx.fillStyle = "#000"; octx.fillRect(0, 0, W, H);
      const hh = H / 2, y = H / 4;
      octx.drawImage(grab, 0, y, W / 2, hh);
      octx.drawImage(grab, W / 2, y, W / 2, hh); octx.drawImage(tmp, W / 2, y, W / 2, hh);
    } else {
      octx.drawImage(grab, 0, 0); octx.drawImage(tmp, 0, 0);
    }
  }

  async function loop() {
    while (running) {
      if (hasBg && !busy && video.readyState >= 2) {
        busy = true;
        const t = performance.now();
        try { await frame(); } catch (e) { console.error(e); setStatus("Алдаа: " + e.message); running = false; }
        busy = false;
        const dt = performance.now() - t;
        fps = fps ? 0.9 * fps + 0.1 * (1000 / dt) : 1000 / dt;
        if (performance.now() - last > 300) { fpsEl.textContent = fps.toFixed(1); last = performance.now(); }
      }
      await new Promise((r) => requestAnimationFrame(r));
    }
  }

  // ---- controls -------------------------------------------------------------------------------
  btnStart.onclick = start;
  btnBg.onclick = () => { if (running && !busy) captureBackground(); };
  const views = ["Эффект", "Mask", "Өмнө | Дараа"];
  btnView.onclick = () => { view = (view + 1) % 3; btnView.textContent = "Харагдац: " + views[view]; };
  btnMethod.onclick = () => { useHsv = !useHsv; prob = null; btnMethod.textContent = "Арга: " + (useHsv ? "HSV босго" : "U-Net"); };
  btnEdge.onclick = () => { edgeOn = !edgeOn; btnEdge.textContent = "Ирмэг цэвэрлэх: " + (edgeOn ? "асаалттай" : "унтраалттай"); };
  thrIn.oninput = () => { thr = parseFloat(thrIn.value); thrVal.textContent = thr.toFixed(2); };

  // stop the camera when the presenter leaves this slide
  document.addEventListener("slidechange", (e) => { if (!e.detail.slide.contains(root) && e.detail.slide !== root && running) stop(); });

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    btnStart.disabled = true; setStatus("Энэ browser камер дэмжихгүй байна (HTTPS эсвэл localhost хэрэгтэй).");
  }
})();
