// Minimal slide engine: keyboard / click / swipe navigation, #hash deep links, overview, lightbox, auto-scaling 16:9 stage.
(function () {
  const slides = Array.from(document.querySelectorAll(".slide"));
  const stage = document.querySelector(".stage");
  const wrap = document.querySelector(".stage-wrap");
  const counter = document.querySelector(".counter");
  const progress = document.querySelector(".progress");
  const overview = document.querySelector(".overview");
  const lightbox = document.querySelector(".lightbox");
  const lbImg = lightbox.querySelector("img");
  let cur = 0;

  function fromHash() {
    const n = parseInt(location.hash.replace("#", ""), 10);
    return Number.isFinite(n) ? Math.min(Math.max(n - 1, 0), slides.length - 1) : 0;
  }
  function show(i, push = true) {
    cur = Math.min(Math.max(i, 0), slides.length - 1);
    slides.forEach((s, k) => s.classList.toggle("active", k === cur));
    counter.textContent = `${cur + 1} / ${slides.length}`;
    progress.style.width = `${((cur + 1) / slides.length) * 100}%`;
    if (push) history.replaceState(null, "", `#${cur + 1}`);
    overview.querySelectorAll("button").forEach((b, k) => b.classList.toggle("cur", k === cur));
    document.dispatchEvent(new CustomEvent("slidechange", { detail: { index: cur, slide: slides[cur] } }));
  }
  function scale() {
    const W = 1280, H = 720, pad = 24;
    const s = Math.min((wrap.clientWidth - pad * 2) / W, (wrap.clientHeight - pad * 2) / H);
    stage.style.transform = `scale(${Math.max(s, 0.2)})`;
  }

  // overview
  slides.forEach((s, k) => {
    const b = document.createElement("button");
    const t = s.querySelector("h1, h2");
    b.innerHTML = `<div class="num">${k + 1}</div><div class="ttl"></div>`;
    b.querySelector(".ttl").textContent = t ? t.textContent : `Slide ${k + 1}`;
    b.addEventListener("click", () => { toggleOverview(false); show(k); });
    overview.appendChild(b);
  });
  function toggleOverview(force) {
    const open = force === undefined ? !overview.classList.contains("open") : force;
    overview.classList.toggle("open", open);
  }

  // lightbox
  document.querySelectorAll(".slide img").forEach((img) =>
    img.addEventListener("click", () => { lbImg.src = img.src; lbImg.alt = img.alt; lightbox.classList.add("open"); }));
  lightbox.addEventListener("click", () => lightbox.classList.remove("open"));

  function fullscreen() {
    if (!document.fullscreenElement) document.documentElement.requestFullscreen?.();
    else document.exitFullscreen?.();
  }

  document.addEventListener("keydown", (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.target.closest && e.target.closest("input, select, textarea")) return;
    if (e.target.closest && e.target.closest(".slide button") && (e.key === " " || e.key === "Enter")) return;
    if (lightbox.classList.contains("open")) { if (["Escape", " ", "Enter"].includes(e.key)) lightbox.classList.remove("open"); return; }
    switch (e.key) {
      case "ArrowRight": case "PageDown": case " ": case "Enter": e.preventDefault(); show(cur + 1); break;
      case "ArrowLeft": case "PageUp": case "Backspace": e.preventDefault(); show(cur - 1); break;
      case "Home": show(0); break;
      case "End": show(slides.length - 1); break;
      case "f": case "F": fullscreen(); break;
      case "o": case "O": toggleOverview(); break;
      case "Escape": toggleOverview(false); break;
    }
  });
  document.querySelector(".navbtn.prev").addEventListener("click", () => show(cur - 1));
  document.querySelector(".navbtn.next").addEventListener("click", () => show(cur + 1));
  document.querySelector("[data-act=overview]").addEventListener("click", () => toggleOverview());
  document.querySelector("[data-act=fullscreen]").addEventListener("click", fullscreen);

  // swipe
  let x0 = null;
  wrap.addEventListener("touchstart", (e) => { x0 = e.touches[0].clientX; }, { passive: true });
  wrap.addEventListener("touchend", (e) => {
    if (x0 === null) return;
    const dx = e.changedTouches[0].clientX - x0;
    if (Math.abs(dx) > 50) show(cur + (dx < 0 ? 1 : -1));
    x0 = null;
  });

  window.addEventListener("resize", scale);
  window.addEventListener("hashchange", () => show(fromHash(), false));
  scale();
  show(fromHash(), false);
})();
