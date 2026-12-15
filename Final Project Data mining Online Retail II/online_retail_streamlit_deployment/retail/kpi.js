// Hanya elemen komponen ini yang diubah. Semua nilai uang dihitung dalam penny.
export default function renderKpi({parentElement, data}) {
  const root = parentElement.querySelector(".counter-root");
  if (!root || !data?.cards?.length) return;
  const rows = data.cards;
  const signature = JSON.stringify([data.scope, rows]);
  const previous = root.__oriAnimation;
  if (previous) previous.stop();

  const money = new Intl.NumberFormat("en-GB", {
    style: "currency", currency: "GBP", currencyDisplay: "symbol",
    minimumFractionDigits: 2, maximumFractionDigits: 2, useGrouping: true
  });
  const counts = new Intl.NumberFormat("en-GB", {maximumFractionDigits: 0, useGrouping: true});

  // DOM tetap stabil sepanjang animasi, termasuk simbol mata uang dan separator.
  let tiles = root.querySelectorAll(".counter-tile");
  if (tiles.length !== rows.length) {
    const grid = document.createElement("div");
    grid.className = "counter-grid " + (rows.length === 2 ? "pair" : "strip");
    rows.forEach((row, i) => {
      const tile = document.createElement("article");
      tile.className = "counter-tile" + (i === 0 ? " revenue" : "");
      const name = document.createElement("div");
      name.className = "counter-label";
      const number = document.createElement("strong");
      number.className = "counter-value";
      number.setAttribute("aria-hidden", "true");
      const hint = document.createElement("div");
      hint.className = "counter-hint";
      const reader = document.createElement("span");
      reader.className = "counter-reader";
      reader.setAttribute("role", "status");
      reader.setAttribute("aria-atomic", "true");
      tile.append(name, number, reader, hint);
      grid.appendChild(tile);
    });
    root.replaceChildren(grid);
    tiles = root.querySelectorAll(".counter-tile");
  }
  const output = [];
  const same = previous && previous.signature === signature;
  rows.forEach((row,i) => {
    const tile = tiles[i];
    tile.querySelector(".counter-label").textContent = row.label;
    tile.querySelector(".counter-hint").textContent = row.hint;
    if (!same) tile.querySelector(".counter-reader").textContent = row.text;
    output.push(tile.querySelector(".counter-value"));
  });
  const motion = window.matchMedia?.("(prefers-reduced-motion: reduce)");
  const start = rows.map((r,i) => {
    const n = previous?.values[i];
    if (!Number.isSafeInteger(n)) return 0;
    return !same && n === r.units ? 0 : n;
  });
  // Jika filter berganti, lanjutkan dari angka terakhir yang benar-benar terlihat.
  const duration = 800;
  const timeline = same ? previous.timeline : {origin: performance.now(), from: start};
  let handle = 0;
  let stopped = false;
  const state = {signature, timeline, values: start.slice(), stop};
  root.__oriAnimation = state;

  function stop() {
    stopped = true;
    if (handle) cancelAnimationFrame(handle);
    motion?.removeEventListener?.("change", onMotion);
  }
  function onMotion() {
    if (motion?.matches) finish();
  }
  function valid() {
    return !stopped && root.__oriAnimation === state;
  }
  function finish() {
    if (!valid()) return;
    rows.forEach((row,i) => {
      state.values[i] = row.units;
      output[i].textContent = row.text;
    });
    state.complete = true;
    stop();
  }
  function tick(now) {
    if (!valid()) { stop(); return; }
    const elapsed = Math.max(0, now - timeline.origin);
    if (elapsed >= duration || motion?.matches) { finish(); return; }
    const progress = 1 - Math.pow(1 - elapsed / duration, 3);
    rows.forEach((row, i) => {
      if (row.units == null) {
        state.values[i] = null;
        output[i].textContent = row.text;
        return;
      }
      const from = timeline.from[i];
      const units = Math.round(from + (row.units - from) * progress);
      state.values[i] = units;
      const display = row.money ? money.format(units / 100) : counts.format(units);
      if (output[i].textContent !== display) output[i].textContent = display;
    });
    handle = requestAnimationFrame(tick);
  }
  if (motion?.matches || (same && previous.complete)) {
    finish();
  } else {
    motion?.addEventListener?.("change",onMotion);
    tick(same ? performance.now() : timeline.origin);
  }
  // Pembersihan satu instance tidak membatalkan instance berikutnya.
  return stop;
}
