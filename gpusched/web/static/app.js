/* GPU Cluster & Parallel OS Control Dashboard — front end (vanilla JS, no build step). */
"use strict";
const $ = (s, el = document) => el.querySelector(s);
const esc = Charts.esc;
const CLASSES = ["interactive", "batch", "long"];
const CC = { interactive: "#f97316", batch: "#2563eb", long: "#16a34a" };
const CL = { interactive: "Interactive", batch: "Batch", long: "Long-running" };
const ABBR = { i: "interactive", b: "batch", l: "long" };
const PHASE_COLOR = { 1: "blue", 2: "teal", 3: "purple", 4: "orange", 5: "red" };
const HEX = { blue: "#2563eb", teal: "#0d9488", purple: "#7c3aed", orange: "#d97706", red: "#dc2626" };
const NODE_COLOR = { ok: "#16a34a", busy: "#2563eb", hot: "#f97316", degraded: "#dc2626", cordoned: "#94a3b8", off: "#475569",
  booting: "#8b5cf6", "link down": "#b91c1c", upgrading: "#0ea5e9" };
let REG = null, ST = null, SEQ = -1, EVENTS = [], HIST = [], page = null, pollN = 0;
const SEL = { job: null, gpu: null };
window.onerror = (m, s, l) => { const d = document.getElementById("jserr"); if (d) d.textContent += `${m} @${l}\n`; };

// ------------------------------------------------------------------ helpers
async function api(path) { const r = await fetch(path); return r.json(); }
async function cmd(body, quiet) {
  const r = await fetch("/api/cmd", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const j = await r.json();
  if (!quiet || !j.ok) toast(j.msg, !j.ok);
  poll();
  return j;
}
function toast(msg, err) {
  const d = document.createElement("div");
  d.textContent = msg; if (err) d.className = "err";
  $("#toast").appendChild(d); setTimeout(() => d.remove(), err ? 6000 : 3200);
}
function h(html) { const t = document.createElement("template"); t.innerHTML = html.trim(); return t.content.firstElementChild; }
function fmtT(s) { s = Math.max(0, Math.round(s)); const hh = Math.floor(s / 3600), mm = Math.floor(s % 3600 / 60), ss = s % 60; return (hh ? hh + ":" : "") + String(mm).padStart(hh ? 2 : 1, "0") + ":" + String(ss).padStart(2, "0"); }
function money(v) { return "$" + (+v).toLocaleString(undefined, { maximumFractionDigits: v < 100 ? 2 : 0 }); }
function md(text) {  // tiny markup: ## heading, - bullet, **bold**, `code`
  const inl = s => esc(s).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/`(.+?)`/g, "<code>$1</code>");
  let out = "", inList = false;
  for (const line of text.split("\n")) {
    if (line.startsWith("- ")) { if (!inList) { out += "<ul>"; inList = true; } out += `<li>${inl(line.slice(2))}</li>`; continue; }
    if (inList) { out += "</ul>"; inList = false; }
    if (line.startsWith("## ")) out += `<h5>${inl(line.slice(3))}</h5>`;
    else if (line.trim()) out += `<p>${inl(line)}</p>`;
  }
  return out + (inList ? "</ul>" : "");
}
function width(el) { return Math.max(320, Math.min(980, (el.clientWidth || 700) - 4)); }
function focused(el) { return el && document.activeElement === el; }

// A labelled slider row bound to the live state. get(st) -> value; set(v) sends the command.
function knob(form, { label, min, max, step = 1, get, set, fmt = v => v, help = "" }) {
  const id = "k" + Math.random().toString(36).slice(2);
  form.insertAdjacentHTML("beforeend", `<label for="${id}" title="${esc(help)}">${esc(label)}</label>
    <input id="${id}" type="range" min="${min}" max="${max}" step="${step}"><span class="val"></span>`);
  const inp = $("#" + id, form), val = inp.nextElementSibling;
  let dragging = false;
  inp.addEventListener("input", () => { dragging = true; val.textContent = fmt(+inp.value); });
  inp.addEventListener("change", () => { dragging = false; set(+inp.value); });
  return st => { const v = get(st); if (v === undefined || v === null) return; if (!dragging && !focused(inp)) inp.value = v; if (!dragging) val.textContent = fmt(+v); };
}
function toggle(el, { label, get, set }) {
  const d = h(`<label class="switch"><input type="checkbox"> ${esc(label)}</label>`);
  el.appendChild(d);
  const cb = $("input", d);
  cb.addEventListener("change", () => set(cb.checked));
  return st => { cb.checked = !!get(st); };
}
function selectBox(el, { label, options, get, set }) {
  const d = h(`<label class="switch">${esc(label)} <select>${options.map(o => `<option value="${esc(o[0])}">${esc(o[1])}</option>`).join("")}</select></label>`);
  el.appendChild(d);
  const s = $("select", d);
  s.addEventListener("change", () => set(s.value));
  return st => { if (!focused(s)) s.value = get(st); };
}

// ------------------------------------------------------------------ polling
async function poll() {
  const wantHist = pollN++ % 4 === 0 || !HIST.length;
  let st;
  try { st = await api(`/api/state?since=${SEQ}&hist=${wantHist ? 1 : 0}`); } catch (e) { return; }
  if (st.history) HIST = st.history;
  ST = st;
  if (st.seq < SEQ) EVENTS = [];  // reset/restore
  EVENTS = EVENTS.concat(st.events).slice(-2000);
  SEQ = st.seq;
  renderHeader(st);
  if (page && page.update) { try { page.update(st); } catch (e) { console.error(e); window.onerror(String(e), "", 0); } }
}

// ------------------------------------------------------------------ header
function renderHeader(st) {
  const s = $("#status");
  if (!s.dataset.built) {
    s.dataset.built = 1;
    s.innerHTML = `<span class="pill dark" id="hb"></span><span class="pill" id="hh"></span><span class="clock" id="hc"></span>
      <button class="btn" id="hrun"></button><button class="btn" id="hstep" title="advance the clock by 10 simulated minutes">+10 min</button><select id="hspeed" title="simulation speed">${[1, 10, 60, 300, 900, 3600].map(v => `<option value="${v}">${v}×</option>`).join("")}</select>
      <select id="hsc" title="scenario"></select><button class="btn" id="hreset" title="restart the scenario">⟲</button>
      <button class="btn" id="hts" title="timestamp this moment">⏱</button><button class="btn" id="hdump" title="snapshot (dump state)">💾</button>
      <a class="btn" href="#/live" title="active alerts"><span id="hal">🔔 0</span></a>`;
    $("#hrun").onclick = () => cmd({ cmd: ST.running ? "pause" : "run" }, true);
    $("#hstep").onclick = () => cmd({ cmd: "step", seconds: 600 }, true);
    $("#hspeed").onchange = e => cmd({ cmd: "speed", value: +e.target.value }, true);
    $("#hreset").onclick = () => cmd({ cmd: "reset", scenario: $("#hsc").value });
    $("#hts").onclick = () => { const n = prompt("Note for this timestamp:", ""); if (n !== null) cmd({ cmd: "timestamp", note: n }); };
    $("#hdump").onclick = () => cmd({ cmd: "dump" });
  }
  $("#hb").textContent = st.real ? (st.backend.dry_run ? "real · dry run" : "real GPUs") : "simulator";
  const hh = $("#hh"); hh.className = "pill " + st.health; hh.textContent = { ok: "all targets met", warn: "1 target missed", bad: "targets missed" }[st.health];
  $("#hc").textContent = "t = " + st.clock;
  $("#hrun").textContent = st.running ? "⏸ Pause" : "▶ Run";
  if (!focused($("#hspeed"))) $("#hspeed").value = String(st.speed);
  $("#hspeed").disabled = st.real;
  const sc = $("#hsc");
  if (sc.options.length !== st.scenarios.length) sc.innerHTML = st.scenarios.map(x => `<option>${esc(x)}</option>`).join("");
  if (!focused(sc)) sc.value = st.scenario;
  sc.disabled = $("#hreset").disabled = $("#hstep").disabled = st.real;
  $("#hal").textContent = "🔔 " + st.alerts.active.length;
}

// ------------------------------------------------------------------ GPU map
function gpuColor(g, mode) {
  if (g.f) return null;
  if (mode === "class") return g.c ? Charts.mix(CC[ABBR[g.c]], "#ffffff", 0.08 * ((g.o || "").charCodeAt(2) % 4)) : "#e2e8f0";
  if (mode === "util") return Charts.ramp(g.u / 100);
  if (mode === "temp") return Charts.ramp((g.t - 25) / 65, Charts.HEAT);
  if (mode === "power") return Charts.ramp(g.p / 700, ["#f0fdf4", "#86efac", "#16a34a", "#14532d"]);
  if (mode === "mem") return Charts.ramp(g.m / 80, ["#faf5ff", "#c4b5fd", "#7c3aed", "#3b0764"]);
  if (mode === "ecc") return g.e > 0 ? Charts.ramp(Math.log10(1 + g.e) / 3.3, ["#fef9c3", "#fb923c", "#dc2626", "#7f1d1d"]) : "#e2e8f0";
  return "#e2e8f0";
}
const MAP_MODES = [["class", "Workload class"], ["util", "SM utilisation"], ["temp", "Temperature"], ["power", "Power"], ["mem", "VRAM"], ["ecc", "ECC errors"]];

function mapPanel(el, opt = {}) {
  el.innerHTML = `<div class="row"><b style="font-size:13px">GPU map</b><span class="hint" style="margin:0">click a GPU for details & actions</span>
    <span style="flex:1"></span><label class="switch">colour by <select class="mm">${MAP_MODES.map(m => `<option value="${m[0]}">${m[1]}</option>`).join("")}</select></label></div>
    <div class="racks"></div><div class="legend"></div><div class="gpuinfo" style="display:none"></div>`;
  const mm = $(".mm", el); mm.value = opt.mode || "class";
  mm.onchange = () => upd(ST);
  el.addEventListener("click", e => {
    const g = e.target.closest(".gpu"); if (!g) return;
    SEL.gpu = [+g.dataset.n, +g.dataset.g];
    const owner = ST.nodes[SEL.gpu[0]].gpus[SEL.gpu[1]].o; if (owner) SEL.job = owner;
    upd(ST); if (page && page.update) page.update(ST);
  });
  function upd(st) {
    const mode = mm.value, racks = {};
    st.nodes.forEach((n, i) => (racks[n.rack] = racks[n.rack] || []).push([i, n]));
    $(".racks", el).innerHTML = Object.entries(racks).map(([r, nodes]) => `<div class="rack"><div class="rt">rack ${r}</div><div class="nodes">${nodes.map(([i, n]) => {
      const used = n.gpus.filter(g => g.o).length, off = ["off", "booting"].includes(n.status);
      return `<div class="node ${off ? "off" : ""}" style="border-color:${NODE_COLOR[n.status] || "#cbd5e1"}" title="${esc(n.detail)}">
        <div class="nh"><b>${n.name}</b><span>${used}/${n.gpus.length}</span><span class="st" style="color:${NODE_COLOR[n.status]}">${n.status}</span></div>
        <div class="doms">${n.domains.map(d => `<div class="dom" style="grid-template-columns:repeat(${Math.min(4, d.length)},30px)">${d.map(gi => {
          const g = n.gpus[gi], col = gpuColor(g, mode), selG = SEL.gpu && SEL.gpu[0] === i && SEL.gpu[1] === gi;
          const cls = ["gpu", g.f ? "fault" : "", selG ? "sel" : "", g.o && g.o === SEL.job ? "jobsel" : "", g.ck ? "ck" : ""].join(" ");
          const mark = g.f ? "✕" : g.th ? "🔥" : g.s ? "🐢" : g.d ? "⚠" : "";
          const tip = `n${i}/${gi} · ${g.o ? g.o : "free"} · ${g.u}% util · ${g.m} GB · ${g.t}°C · ${g.p} W · ECC ${g.e}`;
          return `<div class="${cls}" data-n="${i}" data-g="${gi}" style="${col ? "background:" + col : ""}" title="${esc(tip)}">${mark}${g.pr ? '<span class="pr"></span>' : ""}</div>`;
        }).join("")}</div>`).join("")}</div>${opt.versions ? `<div class="hint" style="margin-top:3px">driver ${esc(n.version)}</div>` : ""}</div>`;
    }).join("")}</div></div>`).join("");
    const lg = $(".legend", el);
    if (mode === "class") lg.innerHTML = CLASSES.map(c => `<span><i style="background:${CC[c]}"></i>${CL[c]}</span>`).join("") +
      `<span><i style="background:#e2e8f0"></i>free</span><span>▨ checkpointing</span><span><i style="background:#facc15;border-radius:50%"></i>protected</span><span>✕ failed</span><span>🔥 throttled</span><span>🐢 straggler</span><span>⚠ HBM degrading</span><span>┆ NVLink domain</span>`;
    else lg.innerHTML = `<span>low</span><span class="ramp" style="background:linear-gradient(90deg,${[0, .25, .5, .75, 1].map(t => gpuColor({ u: t * 100, t: 25 + t * 65, p: t * 700, m: t * 80, e: 10 ** (t * 3.3) - 1, c: null }, mode)).join(",")})"></span><span>high</span>`;
    lg.innerHTML += Object.entries(NODE_COLOR).map(([k, c]) => `<span style="color:${c}">▢ ${k}</span>`).join("");
    const info = $(".gpuinfo", el);
    if (SEL.gpu && st.nodes[SEL.gpu[0]]) {
      const [n, gi] = SEL.gpu, g = st.nodes[n].gpus[gi];
      info.style.display = "";
      if (!info.dataset.key || info.dataset.key !== n + "/" + gi) {
        info.dataset.key = n + "/" + gi;
        info.innerHTML = `<div class="txt"></div><div class="row">
          <button class="btn" data-a="benchmark">⚡ Benchmark</button>
          <button class="btn danger" data-a="ecc">Inject ECC error</button><button class="btn danger" data-a="thermal">Thermal spike</button>
          <button class="btn danger" data-a="straggler">Throttle 50%</button><button class="btn danger" data-a="hbm">Start HBM degradation</button>
          <button class="btn" data-a="repair">Repair</button><button class="btn" data-a="restore">Full speed</button>
          <button class="btn danger" data-a="link">Drop node link</button><button class="btn" data-a="cordon">Cordon node</button>
          <button class="btn" data-a="uncordon">Uncordon</button><button class="btn" data-a="drain">Drain node</button></div>`;
        info.onclick = e => {
          const a = e.target.dataset.a; if (!a) return;
          const m = { benchmark: { cmd: "benchmark", node: n, gpu: gi }, repair: { cmd: "repair", node: n, gpu: gi }, restore: { cmd: "restore_speed", node: n, gpu: gi },
            cordon: { cmd: "cordon", node: n, on: true }, uncordon: { cmd: "cordon", node: n, on: false }, drain: { cmd: "drain", node: n } }[a]
            || { cmd: "fault", kind: a, node: n, gpu: gi };
          cmd(m);
        };
      }
      $(".txt", info).innerHTML = `<b>n${n}/gpu${gi}</b> · ${g.o ? `<b class="cls-${g.c}">${esc(g.o)}</b> (prio ${g.pri})` : "free"} · ${g.u}% SM · ${g.m} GB VRAM · ${g.t}°C · ${g.p} W · ECC ${g.e}
        ${g.f ? ' · <b style="color:#dc2626">FAILED</b>' : ""}${g.th ? " · 🔥 throttled" : ""}${g.s ? " · 🐢 straggler" : ""}${g.d ? " · ⚠ HBM degrading" : ""} · driver ${esc(st.nodes[n].version)}`;
    } else info.style.display = "none";
  }
  return upd;
}

// ------------------------------------------------------------------ KPI tiles
function kpiTiles(st) {
  const k = st.kpis, t = st.targets;
  const lv = (ok, near) => ok ? "" : near ? "warn" : "bad";
  const tiles = [
    ["GPU utilisation", k.util_now.toFixed(0) + "%", `avg ${k.util.toFixed(0)}% · target ≥${t.util}%`, lv(k.util >= t.util || k.queued_gpus === 0, k.util >= t.util - 15)],
    ["Interactive p95 wait", k.interactive_p95.toFixed(0) + "s", `target ≤${t.interactive_p95}s`, lv(k.interactive_p95 <= t.interactive_p95, k.interactive_p95 <= 2 * t.interactive_p95)],
    ["Batch avg wait", (k.batch_wait / 60).toFixed(1) + "m", `${k.queued.batch} queued`, k.batch_wait < 1800 ? "" : "warn"],
    ["Long max wait", (k.long_wait / 60).toFixed(0) + "m", `target ≤${(t.long_wait / 60).toFixed(0)}m`, lv(k.long_wait <= t.long_wait, k.long_wait <= 1.5 * t.long_wait)],
    ["Preemptions / h", k.preempt_per_h.toFixed(1), `target ≤${t.preempt_per_h}`, lv(k.preempt_per_h <= t.preempt_per_h, k.preempt_per_h <= 2 * t.preempt_per_h)],
    ["Lost work", k.lost_gpu_h.toFixed(1), "GPU-hours", k.lost_gpu_h < 5 ? "" : "warn"],
    ["Burn rate", money(st.cost.burn_hr || 0) + "/h", `${(st.cost.facility_kw || 0).toFixed(0)} kW · PUE ${(st.cost.pue || 0).toFixed(2)}`, "info"],
    ["Efficiency", (st.cost.tflops_per_w || 0).toFixed(2), "TFLOPS / W", "info"],
  ];
  return `<div class="kpis">${tiles.map(([l, v, s, c]) => `<div class="kpi ${c}"><div class="l">${l}</div><div class="v">${v}</div><div class="s">${s}</div></div>`).join("")}</div>`;
}

// ------------------------------------------------------------------ diagrams
function diagram(nodes, edges, W, H) {
  const by = Object.fromEntries(nodes.map(n => [n.id, n]));
  const clip = (a, b) => {  // point on a's border toward b
    const cx = a.x + a.w / 2, cy = a.y + a.h / 2, dx = b.x + b.w / 2 - cx, dy = b.y + b.h / 2 - cy;
    const s = Math.min(Math.abs(a.w / 2 / (dx || 1e-9)), Math.abs(a.h / 2 / (dy || 1e-9)));
    return [cx + dx * s, cy + dy * s];
  };
  let g = `<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="#475569"/></marker></defs>`;
  edges.forEach(e => {
    const a = by[e.from], b = by[e.to];
    const [x1, y1] = clip(a, b), [x2, y2] = clip(b, a);
    const mx = (x1 + x2) / 2 + (e.bend || 0), my = (y1 + y2) / 2 - Math.abs(e.bend || 0) / 3;
    g += `<path d="M${x1} ${y1} Q${mx} ${my} ${x2} ${y2}" fill="none" stroke="${e.color || "#475569"}" stroke-width="1.6" ${e.dash ? 'stroke-dasharray="5 4"' : ""} marker-end="url(#ar)" ${e.both ? 'marker-start="url(#ar)"' : ""}/>`;
    if (e.label) g += `<text x="${mx}" y="${my - 4}" text-anchor="middle" font-size="10.5" fill="#334155" paint-order="stroke" stroke="#fff" stroke-width="3">${esc(e.label)}</text>`;
  });
  nodes.forEach(n => {
    g += `<rect x="${n.x}" y="${n.y}" width="${n.w}" height="${n.h}" rx="8" fill="${n.fill || "#fff"}" stroke="${n.color || "#94a3b8"}" stroke-width="${n.bold ? 2.5 : 1.5}"/>`;
    if (n.badge) g += `<rect x="${n.x + 8}" y="${n.y + 7}" width="${n.badge.length * 6.6 + 10}" height="16" rx="3" fill="${n.color}"/><text x="${n.x + 13}" y="${n.y + 19}" font-size="10" font-weight="700" fill="#fff">${esc(n.badge)}</text>`;
    const ty = n.badge ? n.y + 40 : n.y + n.h / 2 - ((n.lines || []).length * 7) + 4;
    g += `<text x="${n.x + n.w / 2}" y="${ty}" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">${esc(n.label)}</text>`;
    (n.lines || []).forEach((l, i) => { g += `<text x="${n.x + n.w / 2}" y="${ty + 16 + i * 14}" text-anchor="middle" font-size="10.5" fill="#475569">${esc(l)}</text>`; });
  });
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" font-family="Helvetica, Arial, sans-serif" xmlns="http://www.w3.org/2000/svg"><rect width="${W}" height="${H}" fill="#ffffff"/>${g}</svg>`;
}

function hierarchyDiagram(st) {
  const ag = st ? st.agents : null, health = st ? st.health : "ok";
  const HC = { ok: "#16a34a", warn: "#d97706", bad: "#dc2626" };
  const N = [
    { id: "op", x: 20, y: 20, w: 190, h: 70, label: "Operator", lines: ["dashboard buttons, API", "timestamp · dump · kill"], color: "#0f172a" },
    { id: "sup", x: 330, y: 14, w: 340, h: 86, label: "Supervisor", badge: "CLUSTER LEVEL", color: HC[health], bold: true,
      lines: [st ? (st.autopilot ? "autopilot ON · " : "autopilot OFF · ") + "health " + health : "feedback loop · shares · preemption", st ? st.decision.slice(0, 54) : ""] },
    { id: "kpi", x: 790, y: 20, w: 190, h: 70, label: "KPIs vs targets", lines: ["from backend events & telemetry", "p95 wait · util · long wait · cost"], color: "#7c3aed", fill: "#faf5ff" },
  ];
  const cls = CLASSES.map((c, i) => ({ id: c, x: 20 + i * 245, y: 160, w: 225, h: 92, label: CL[c] + " agent", color: CC[c], bold: true, fill: Charts.mix(CC[c], "#ffffff", .9),
    lines: ag ? [`${ag[c].queue_policy} · ${ag[c].placement}${ag[c].optimizer ? " · optimizer" : ""}${ag[c].strict ? " · strict" : ""}`,
      `queue ${ag[c].queue} · ${ag[c].usage} GPUs / share ${ag[c].ent}`] : ["own queue + algorithms"] }));
  const fac = { id: "fac", x: 760, y: 150, w: 220, h: 112, label: "Facility agents", color: "#0d9488", fill: "#f0fdfa",
    lines: st ? [`autoscaler ${st.autoscaler.enabled ? "on" : "off"} · cloud ${st.cloud.enabled ? "on" : "off"}`, `chaos ${st.chaos.enabled ? "on" : "off"} · canary ${st.canary.status}`,
      `maintenance · cost ${money(st.cost.burn_hr || 0)}/h`, `${st.alerts.active.length} active alert(s)`] : ["autoscaler · cloud burst · chaos", "canary · maintenance · cost"] };
  const nodes = { id: "nodes", x: 20, y: 310, w: 960, h: 58, label: "Node agents  " + (st ? st.nodes.map(n => n.name + ":" + n.status).join("  ") : "n0 … nN"),
    lines: ["health · telemetry · auto-cordon on faults"], color: "#475569" };
  const be = { id: "be", x: 220, y: 412, w: 560, h: 62, label: st ? `Backend: ${st.real ? (st.backend.dry_run ? "RealBackend (dry run)" : "RealBackend — real GPUs") : "SimBackend — simulated GPUs"}` : "Backend",
    lines: ["launch · stop · checkpoint · telemetry (util, VRAM, temp, power, ECC)"], color: "#0f172a", fill: "#f8fafc" };
  const E = [{ from: "op", to: "sup", label: "commands" }, { from: "kpi", to: "sup", label: "every 60 s" },
    ...CLASSES.map(c => ({ from: "sup", to: c, label: c === "batch" ? "budgets & parameters" : "" })), { from: "sup", to: "fac", label: "" },
    ...CLASSES.map(c => ({ from: c, to: "nodes", label: c === "batch" ? "place jobs" : "" })), { from: "fac", to: "nodes", label: "power · drain · upgrade" },
    { from: "nodes", to: "be", label: "", both: true }];
  return diagram([...N, ...cls, fac, nodes, be], E, 1000, 490);
}

const STATIC_DIAGRAMS = {
  loop: () => diagram([
    { id: "m", x: 30, y: 40, w: 220, h: 90, label: "Measure", lines: ["interactive p95 wait, utilisation,", "long wait, preemptions/h,", "fragmentation, demand"], color: "#7c3aed" },
    { id: "c", x: 390, y: 40, w: 220, h: 90, label: "Compare with targets", lines: ["SLO violated? by how much?", "which class is starving?"], color: "#d97706" },
    { id: "a", x: 750, y: 40, w: 220, h: 90, label: "Adjust parameters", lines: ["headroom · preempt wait · shares", "aging · reclaim wait", "ckpt interval · optimizer weight"], color: "#2563eb" },
    { id: "s", x: 390, y: 200, w: 220, h: 80, label: "Agents schedule", lines: ["class agents place jobs", "within budgets; preemption"], color: "#16a34a" }],
    [{ from: "m", to: "c" }, { from: "c", to: "a" }, { from: "a", to: "s", bend: 60 }, { from: "s", to: "m", label: "cluster responds", bend: -60 }], 1000, 300),
  lifecycle: () => diagram([
    { id: "sub", x: 20, y: 120, w: 130, h: 50, label: "submitted", color: "#64748b" },
    { id: "q", x: 220, y: 120, w: 130, h: 50, label: "queued", color: "#d97706" },
    { id: "r", x: 460, y: 120, w: 130, h: 50, label: "running", color: "#2563eb", bold: true },
    { id: "d", x: 720, y: 40, w: 130, h: 50, label: "done", color: "#16a34a" },
    { id: "s", x: 460, y: 260, w: 130, h: 50, label: "suspended", color: "#7c3aed" },
    { id: "k", x: 720, y: 200, w: 130, h: 50, label: "killed", color: "#dc2626" },
    { id: "c", x: 460, y: 10, w: 150, h: 50, label: "cloud (burst)", color: "#0d9488" }],
    [{ from: "sub", to: "q", label: "fits cluster" }, { from: "q", to: "r", label: "agent / allocate now" }, { from: "r", to: "d", label: "finished" },
      { from: "r", to: "q", label: "preempt / fault: rollback to ckpt", bend: 70 }, { from: "r", to: "s", label: "interrupt (ckpt saved)" },
      { from: "s", to: "q", label: "resume", bend: -40 }, { from: "r", to: "k", label: "kill" }, { from: "q", to: "c", label: "waited > threshold" },
      { from: "c", to: "d", label: "finished" }], 880, 330),
  system: () => diagram([
    { id: "br", x: 20, y: 20, w: 200, h: 70, label: "Browser", lines: ["this dashboard", "polls /api/state"], color: "#0f172a" },
    { id: "tk", x: 20, y: 120, w: 200, h: 70, label: "tkinter app", lines: ["original GUI (unchanged)", "python main.py"], color: "#64748b" },
    { id: "cli", x: 20, y: 220, w: 200, h: 70, label: "CLI / Python API", lines: ["--bench, SimEnvironment", "scripts & tests"], color: "#64748b" },
    { id: "srv", x: 300, y: 20, w: 230, h: 90, label: "Web server", lines: ["LiveSession (clock thread)", "/api/* · /metrics", "analytical models"], color: "#2563eb", bold: true },
    { id: "ctl", x: 300, y: 160, w: 230, h: 110, label: "LiveController", lines: ["supervisor + class agents", "node + facility agents", "KPIs · dump/restore · alerts"], color: "#7c3aed", bold: true },
    { id: "sim", x: 620, y: 40, w: 200, h: 80, label: "SimBackend", lines: ["simulated GPUs, faults,", "power, thermal, I/O"], color: "#16a34a" },
    { id: "real", x: 620, y: 170, w: 200, h: 80, label: "RealBackend", lines: ["processes per pod", "CUDA_VISIBLE_DEVICES"], color: "#dc2626" },
    { id: "ln", x: 620, y: 300, w: 160, h: 70, label: "LocalNode", lines: ["this machine", "nvidia-smi"], color: "#dc2626" },
    { id: "rn", x: 820, y: 300, w: 160, h: 70, label: "RemoteNode", lines: ["HTTP + token →", "node daemon"], color: "#dc2626" },
    { id: "gpu", x: 860, y: 170, w: 120, h: 80, label: "GPUs", lines: ["jobs write", "progress.json"], color: "#0f172a" }],
    [{ from: "br", to: "srv", label: "HTTP" }, { from: "srv", to: "ctl" }, { from: "tk", to: "ctl" }, { from: "cli", to: "ctl" },
      { from: "ctl", to: "sim", label: "Backend API" }, { from: "ctl", to: "real" }, { from: "real", to: "ln" }, { from: "real", to: "rn" },
      { from: "ln", to: "gpu" }, { from: "rn", to: "gpu" }], 1000, 390),
  preempt: () => diagram([
    { id: "w", x: 20, y: 40, w: 210, h: 70, label: "Job waits", lines: ["interactive ≥ preempt wait", "or class under its share"], color: "#d97706" },
    { id: "v", x: 290, y: 40, w: 230, h: 70, label: "Choose victims", lines: ["borrowers first · lower priority", "least work since checkpoint"], color: "#7c3aed" },
    { id: "p", x: 580, y: 40, w: 180, h: 70, label: "Preempt", lines: ["release GPUs", "rollback to checkpoint"], color: "#dc2626" },
    { id: "s", x: 820, y: 40, w: 160, h: 70, label: "Start waiting job", color: "#16a34a" },
    { id: "pr", x: 290, y: 150, w: 230, h: 60, label: "Protected jobs never chosen", color: "#facc15" }],
    [{ from: "w", to: "v" }, { from: "v", to: "p" }, { from: "p", to: "s" }, { from: "pr", to: "v", dash: true }], 1000, 230),
};

// ------------------------------------------------------------------ live panels
const PANELS = {
  hierarchy: { title: "Agent hierarchy (live)", build(el) { return st => { el.querySelector(".d").innerHTML = hierarchyDiagram(st); }; }, html: `<div class="d"></div>` },

  cluster: { title: "Cluster", build(el) { const k = h(`<div></div>`), m = h(`<div style="margin-top:12px"></div>`); el.append(k, m); const up = mapPanel(m); return st => { k.innerHTML = kpiTiles(st); up(st); }; } },

  rack: { title: "Rack & NVSwitch heatmap", build(el) { const m = h(`<div></div>`); el.append(m); const up = mapPanel(m, { versions: true, mode: "temp" }); return up; } },

  lifecycle: { title: "Lifecycle controls", sub: "select a job in the tables or on the map", build(el) {
    el.innerHTML = `<div class="row"><b>Selected:</b> <span class="selj tag">none</span>
      <button class="btn primary" data-op="allocate">⚡ Allocate</button><button class="btn" data-op="allocate_preempt">⚡ Allocate + preempt</button>
      <button class="btn" data-op="interrupt">⏸ Suspend</button><button class="btn" data-op="resume">▶ Resume</button>
      <button class="btn" data-op="checkpoint">💾 Checkpoint</button><button class="btn" data-op="protect">🛡 Protect</button>
      <button class="btn danger" data-op="kill">✖ Terminate</button>
      <span>priority</span><input type="number" min="0" max="100" class="prio" style="width:60px"><button class="btn" data-op="priority">Set</button>
      <button class="btn" data-x="bench">⚡ Benchmark GPU</button><button class="btn" data-x="snap">📸 Snapshot</button></div>
      <details style="margin-top:8px"><summary style="cursor:pointer;font-weight:600">➕ Submit a job</summary><div class="row" style="margin-top:6px">
      <select class="sc"><option value="interactive">Interactive</option><option value="batch" selected>Batch</option><option value="long">Long-running</option></select>
      pods <input type="number" class="sp" value="1" min="1" max="64" style="width:55px"> × GPUs <input type="number" class="sg" value="4" min="1" max="16" style="width:55px">
      minutes <input type="number" class="sm" value="20" min="0.1" step="0.1" style="width:70px"> priority <input type="number" class="spr" value="50" min="0" max="100" style="width:55px">
      <input type="text" class="scmd" placeholder="command (real backend, needs --allow-commands)" style="width:260px">
      <button class="btn primary sub">Submit</button></div></details>
      <div class="row" style="margin-top:6px"><span class="hint" style="margin:0">Bulk:</span><button class="btn" data-b="interactive">Interactive burst ×20</button>
      <button class="btn" data-b="batch">Batch upload ×50</button><button class="btn" data-b="long">Long job ×1</button></div>`;
    el.onclick = e => {
      const t = e.target;
      if (t.dataset.op) {
        if (!SEL.job) return toast("select a job first", true);
        if (t.dataset.op === "kill" && !confirm(`Terminate ${SEL.job}? Its progress is lost.`)) return;
        cmd({ cmd: "job", op: t.dataset.op, id: SEL.job, value: +$(".prio", el).value });
      } else if (t.dataset.x === "bench") { if (!SEL.gpu) return toast("click a GPU on the map first", true); cmd({ cmd: "benchmark", node: SEL.gpu[0], gpu: SEL.gpu[1] }); }
      else if (t.dataset.x === "snap") cmd({ cmd: "dump" });
      else if (t.dataset.b) cmd({ cmd: "burst", cls: t.dataset.b, n: { interactive: 20, batch: 50, long: 1 }[t.dataset.b] });
      else if (t.classList.contains("sub")) cmd({ cmd: "submit", cls: $(".sc", el).value, pods: +$(".sp", el).value, gpus_per_pod: +$(".sg", el).value,
        minutes: +$(".sm", el).value, priority: +$(".spr", el).value, command: $(".scmd", el).value });
    };
    let last = null;
    return st => {
      const j = SEL.job ? (st.active.find(a => a.id === SEL.job) || Object.values(st.queues).flat().find(a => a.id === SEL.job)) : null;
      $(".selj", el).innerHTML = j ? `<b class="cls-${(j.cls || "b")[0]}">${esc(SEL.job)}</b> ${j.state || "queued"}${j.prog !== undefined ? " · " + j.prog + "%" : ""}${j.prot ? " · 🛡" : ""}` : (SEL.job ? esc(SEL.job) + " (finished)" : "none");
      if (j && last !== SEL.job && !focused($(".prio", el))) { $(".prio", el).value = j.prio; last = SEL.job; }
    };
  } },

  queues: { title: "Queues", sub: "each class agent's own order · why each job waits", build(el) {
    el.innerHTML = `<div class="grid3">${CLASSES.map(c => `<div><div class="qh" style="background:${CC[c]}"></div><div class="scroll"><table class="t"><thead><tr><th>Job</th><th>GPUs</th><th>Prio</th><th>Wait</th><th>Why waiting</th></tr></thead><tbody data-c="${c}"></tbody></table></div></div>`).join("")}</div>`;
    el.onclick = e => { const tr = e.target.closest("tr[data-id]"); if (tr) { SEL.job = tr.dataset.id; page.update(ST); } };
    return st => CLASSES.forEach((c, i) => {
      const lim = { interactive: st.targets.interactive_p95, batch: 1800, long: st.targets.long_wait }[c];
      el.querySelectorAll(".qh")[i].textContent = `${CL[c]} — ${st.agents[c].queue} waiting · ${st.agents[c].queue_policy}`;
      $(`tbody[data-c=${c}]`, el).innerHTML = st.queues[c].map(j => `<tr class="click ${j.id === SEL.job ? "sel" : j.wait > lim ? "bad" : j.wait > lim / 2 ? "warn" : ""}" data-id="${j.id}"><td>${j.id}</td><td>${j.g}</td><td>${j.prio}</td><td>${fmtT(j.wait)}</td><td>${esc(j.note || "next pass")}</td></tr>`).join("") || `<tr><td colspan="5" class="hint">empty</td></tr>`;
    });
  } },

  jobs: { title: "Running & suspended jobs", build(el) {
    el.innerHTML = `<div class="scroll" style="max-height:360px"><table class="t"><thead><tr><th>Job</th><th>Class</th><th>State</th><th>GPUs</th><th>Placement</th><th>Progress</th><th>Speed</th><th>Ckpt age</th><th>Prio</th><th>Flags</th><th>Note</th></tr></thead><tbody></tbody></table></div>`;
    el.onclick = e => { const tr = e.target.closest("tr[data-id]"); if (tr) { SEL.job = tr.dataset.id; page.update(ST); } };
    return st => { $("tbody", el).innerHTML = st.active.map(j => `<tr class="click ${j.id === SEL.job ? "sel" : j.state === "suspended" ? "warn" : ""}" data-id="${j.id}">
      <td><b class="cls-${j.cls[0]}">${j.id}</b></td><td>${CL[j.cls]}</td><td>${j.state}</td><td>${j.g}</td><td>${esc(j.where)}</td>
      <td><div class="progress" style="width:80px;display:inline-block;vertical-align:middle"><div style="width:${j.prog}%"></div></div> ${j.prog}%</td>
      <td>${j.state === "running" ? j.speed : ""}</td><td>${j.ckpt !== null ? fmtT(j.ckpt) : ""}</td><td>${j.prio}</td>
      <td>${j.prot ? "🛡" : ""}${j.ckn ? "💾" : ""}${j.pre ? "↺" + j.pre : ""}${j.fail ? " ✕" + j.fail : ""}</td><td>${esc(j.note || "")}</td></tr>`).join("") || `<tr><td colspan="11" class="hint">no running jobs</td></tr>`; };
  } },

  events: { title: "Agent decisions & events", build(el) {
    el.innerHTML = `<div class="row"><label class="switch"><input type="checkbox" class="only"> decisions only</label><a class="btn" href="/api/audit">⬇ audit log (JSONL)</a></div><div class="log"></div>`;
    const SRC = { supervisor: "#7c3aed", operator: "#0f172a", backend: "#dc2626", alerts: "#d97706", canary: "#0891b2", autoscaler: "#0d9488", chaos: "#db2777", "cloud-burst": "#0d9488", maintenance: "#9333ea" };
    return () => {
      const only = $(".only", el).checked;
      const ev = EVENTS.filter(e => !only || /^(supervisor|operator|node|alerts|canary|autoscaler|chaos|maintenance|cloud)/.test(e.src) || ["fault", "repair", "timestamp"].includes(e.kind)).slice(-300).reverse();
      $(".log", el).innerHTML = ev.map(e => { const key = Object.keys(SRC).find(k => e.src.startsWith(k)); const dec = key && key !== "backend";
        return `<div><span class="t">${fmtT(e.t)}</span><span class="src" style="color:${SRC[key] || "#475569"}">${esc(e.src)}</span><span class="${dec ? "d" : ""}">${esc(e.msg)}</span></div>`; }).join("");
    };
  } },

  alerts: { title: "Alerts", sub: "SLA breaches & infrastructure", build(el) {
    return st => { el.querySelector(".a").innerHTML = (st.alerts.active.length ? st.alerts.active.map(a => `<div class="alert ${a.level}"><b>${fmtT(a.t)}</b> ${esc(a.msg)}</div>`).join("") : `<div class="alert resolved">No active alerts</div>`) +
      `<details><summary class="hint" style="cursor:pointer">history</summary>${st.alerts.recent.slice().reverse().map(a => `<div class="alert ${a.level}">${fmtT(a.t)} · ${esc(a.msg)}</div>`).join("")}</details>`; };
  }, html: `<div class="a"></div>` },

  params: { title: "Supervisor parameters & targets", sub: "the feedback loop tunes values marked auto", build(el) {
    el.innerHTML = `<div class="row ap"></div><div class="form f"></div><h4 style="margin:12px 0 6px;font-size:13px">Targets (SLOs)</h4><div class="form tg"></div>`;
    const ups = [toggle($(".ap", el), { label: "Autopilot (feedback loop)", get: st => st.autopilot, set: v => cmd({ cmd: "autopilot", on: v }) })];
    let built = false;
    return st => {
      if (!built) {
        built = true;
        st.params.forEach(p => {
          ups.push(knob($(".f", el), { label: p.label, min: p.lo, max: p.hi, step: p.integer ? 1 : (p.hi - p.lo) / 200, help: p.help,
            get: s => s.params.find(x => x.key === p.key).value, set: v => cmd({ cmd: "param", key: p.key, value: v }),
            fmt: v => { const q = ST.params.find(x => x.key === p.key); return (p.integer ? Math.round(v) : v >= 10 ? Math.round(v) : (+v).toFixed(2)) + " " + p.unit + (q.auto && ST.autopilot ? " ⟳" : ""); } }));
        });
        Object.entries(st.target_labels).forEach(([key, [lab, unit]]) => {
          const max = { interactive_p95: 600, util: 100, long_wait: 28800, preempt_per_h: 100 }[key];
          ups.push(knob($(".tg", el), { label: lab, min: 0, max, step: key === "util" ? 1 : 5, get: s => s.targets[key], set: v => cmd({ cmd: "target", key, value: v }), fmt: v => Math.round(v) + " " + unit }));
        });
        const hint = h(`<p class="hint">⟳ = tuned automatically. Dragging a slider takes manual control of that parameter.</p>`); el.appendChild(hint);
      }
      ups.forEach(u => u(st));
    };
  } },

  algorithms: { title: "Allocation algorithms per class agent", build(el) {
    el.innerHTML = `<table class="t"><thead><tr><th>Agent</th><th>Queue order</th><th>Placement</th><th>Optimizer</th><th>Strict</th></tr></thead><tbody></tbody></table>
      <p class="hint">Queue orders: priority+aging, FIFO, SRPT, Tiresias 2D-LAS (least attained service, no estimates), Themis finish-time fairness. The optimizer is a branch-and-bound search over the first 10 queued jobs.</p>`;
    let built = false;
    return st => {
      if (!built) {
        built = true;
        $("tbody", el).innerHTML = CLASSES.map(c => `<tr><td><b style="color:${CC[c]}">${CL[c]}</b></td>
          <td><select data-c="${c}" data-k="queue_policy">${Object.entries(st.queue_policies).map(([l, v]) => `<option value="${v}">${esc(l)}</option>`).join("")}</select></td>
          <td><select data-c="${c}" data-k="placement">${Object.entries(st.placements).map(([l, v]) => `<option value="${v}">${esc(l)}</option>`).join("")}</select></td>
          <td><input type="checkbox" data-c="${c}" data-k="optimizer"></td><td><input type="checkbox" data-c="${c}" data-k="strict"></td></tr>`).join("");
        el.addEventListener("change", e => { const t = e.target; if (!t.dataset.c) return; cmd({ cmd: "algorithm", cls: t.dataset.c, [t.dataset.k]: t.type === "checkbox" ? t.checked : t.value }); });
      }
      el.querySelectorAll("[data-c]").forEach(i => { const a = st.agents[i.dataset.c]; if (focused(i)) return; if (i.type === "checkbox") i.checked = a[i.dataset.k]; else i.value = a[i.dataset.k]; });
    };
  } },

  faults: { title: "Fault trigger panel", sub: "inject → watch recovery", build(el) {
    el.innerHTML = `<div class="row">node <select class="fn"></select> GPU <select class="fg">${[...Array(8).keys()].map(i => `<option>${i}</option>`).join("")}</select>
      <button class="btn danger" data-k="thermal">🔥 Thermal throttle</button><button class="btn danger" data-k="ecc">✕ ECC error</button>
      <button class="btn danger" data-k="link">⛓ Link drop</button><button class="btn danger" data-k="straggler">🐢 Straggler</button><button class="btn danger" data-k="hbm">⚠ HBM degradation</button></div>
      <div class="form f" style="margin-top:10px"></div><div class="row tg"></div>
      <h4 style="margin:12px 0 6px;font-size:13px">Workload profile</h4><div class="row prof"></div>`;
    const ups = [];
    const f = $(".f", el);
    ups.push(knob(f, { label: "Auto-recovery (GPU repair)", min: 60, max: 3600, step: 60, get: s => s.env.repair_time, set: v => cmd({ cmd: "env", attr: "repair_time", value: v }), fmt: v => fmtT(v) }));
    ups.push(knob(f, { label: "Random faults / 1000 GPU-h", min: 0, max: 200, step: 5, get: s => s.env.fault_rate, set: v => cmd({ cmd: "env", attr: "fault_rate", value: v }) }));
    ups.push(toggle($(".tg", el), { label: "Node agents auto-cordon (2+ faults)", get: s => s.env.auto_cordon, set: v => cmd({ cmd: "flag", key: "auto_cordon", on: v }) }));
    el.addEventListener("click", e => { const k = e.target.dataset.k; if (k) cmd({ cmd: "fault", kind: k, node: +$(".fn", el).value, gpu: +$(".fg", el).value }); const p = e.target.dataset.p; if (p) cmd({ cmd: "profile", name: p }); });
    let built = false;
    return st => {
      if (!built) { built = true; $(".fn", el).innerHTML = st.nodes.map((n, i) => `<option value="${i}">${n.name}</option>`).join(""); $(".prof", el).innerHTML = st.profiles.map(p => `<button class="btn" data-p="${esc(p)}">${esc(p)}</button>`).join(""); }
      ups.forEach(u => u(st));
    };
  } },

  power: { title: "Power & thermal", build(el) {
    el.innerHTML = `<div class="form f"></div><div class="row s" style="margin-top:8px"></div><div class="c"></div>`;
    const ups = [knob($(".f", el), { label: "TDP cap per GPU (W)", min: 200, max: 700, step: 25, get: s => s.env.tdp_cap, set: v => cmd({ cmd: "env", attr: "tdp_cap", value: v }), fmt: v => v + " W" })];
    ups.push(selectBox($(".s", el), { label: "Fan curve", options: [["quiet", "quiet (+10 °C)"], ["balanced", "balanced"], ["performance", "performance (−8 °C)"]], get: s => s.env.fan, set: v => cmd({ cmd: "env", attr: "fan", value: v }) }));
    return st => {
      ups.forEach(u => u(st));
      const temps = st.nodes.flatMap(n => n.gpus.map(g => g.t)), thr = st.nodes.flatMap(n => n.gpus).filter(g => g.th).length;
      $(".c", el).innerHTML = `<div class="kpis" style="margin:10px 0">
        <div class="kpi info"><div class="l">Speed factor</div><div class="v">${(st.env.power_factor * 100).toFixed(0)}%</div><div class="s">from the power cap</div></div>
        <div class="kpi ${Math.max(...temps) > 85 ? "bad" : ""}"><div class="l">Hottest GPU</div><div class="v">${Math.max(...temps).toFixed(0)}°C</div><div class="s">throttle at 87°C</div></div>
        <div class="kpi ${thr ? "bad" : ""}"><div class="l">Throttled GPUs</div><div class="v">${thr}</div><div class="s">run at 70% clock</div></div>
        <div class="kpi info"><div class="l">Facility power</div><div class="v">${(st.cost.facility_kw || 0).toFixed(0)} kW</div><div class="s">PUE ${(st.cost.pue || 0).toFixed(2)}</div></div></div>` +
        Charts.line({ title: "Facility power (kW) and throttled GPUs", xlabel: "sim time (min)", series: [{ name: "kW", color: "#d97706", points: HIST.map(x => [x.t / 60, x.kw]) }, { name: "throttled GPUs", color: "#dc2626", points: HIST.map(x => [x.t / 60, x.throttled]) }] }, width(el));
    };
  } },

  qos: { title: "Preemptive priority scheduler (QoS)", build(el) {
    el.innerHTML = `<div class="form f"></div><p class="hint">Interactive jobs (priority 80) may preempt batch (50) and long-running (30) work after waiting the preempt time; a class under its share reclaims GPUs from borrowers after the reclaim time. Protected jobs are never preempted.</p>`;
    const keys = ["reserve", "preempt_wait", "reclaim_wait", "aging"]; let ups = null;
    return st => {
      if (!ups) ups = keys.map(key => { const p = st.params.find(x => x.key === key); return knob($(".f", el), { label: p.label, min: p.lo, max: p.hi, step: p.integer ? 1 : (p.hi - p.lo) / 100, get: s => s.params.find(x => x.key === key).value, set: v => cmd({ cmd: "param", key, value: v }), fmt: v => (p.integer ? Math.round(v) : Math.round(v * 100) / 100) + " " + p.unit }); });
      ups.forEach(u => u(st));
    };
  } },

  cost: { title: "Cost & energy telemetry", build(el) {
    el.innerHTML = `<div class="gauges g"></div><div class="form f" style="margin-top:10px"></div><div class="c"></div>`;
    const ups = [knob($(".f", el), { label: "GPU price ($/GPU-hour)", min: 0.5, max: 10, step: 0.1, get: s => s.cost.gpu_price_hr, set: v => cmd({ cmd: "cost", gpu_price_hr: v }), fmt: v => "$" + (+v).toFixed(2) }),
      knob($(".f", el), { label: "Energy ($/kWh)", min: 0.02, max: 0.5, step: 0.01, get: s => s.cost.energy_price, set: v => cmd({ cmd: "cost", energy_price: v }), fmt: v => "$" + (+v).toFixed(2) })];
    return st => {
      ups.forEach(u => u(st));
      const c = st.cost;
      $(".g", el).innerHTML = Charts.gauge(c.burn_hr || 0, Math.max(200, (c.burn_hr || 0) * 1.3), "burn rate", "#dc2626", "$/hour") + Charts.gauge(c.tflops_per_w || 0, 2, "efficiency", "#16a34a", "TFLOPS/W") +
        Charts.gauge(c.facility_kw || 0, Math.max(60, (c.facility_kw || 0) * 1.3), "facility power", "#d97706", "kW") + Charts.gauge(c.spent || 0, Math.max(100, (c.spent || 0) * 1.2), "spent so far", "#2563eb", "$") +
        Charts.gauge(c.cloud_hr || 0, Math.max(20, (c.cloud_hr || 0) * 1.3), "cloud burst", "#0d9488", "$/hour");
      $(".c", el).innerHTML = Charts.line({ title: "Burn rate ($/h)", xlabel: "sim time (min)", series: [{ name: "$/h", color: "#dc2626", points: HIST.map(x => [x.t / 60, x.burn]) }] }, width(el));
    };
  } },

  storage: { title: "Storage I/O (NVMe cache vs network storage)", build(el) {
    el.innerHTML = `<div class="form f"></div><div class="c"></div>`;
    const f = $(".f", el), ups = [
      knob(f, { label: "NVMe cache hit ratio", min: 0, max: 1, step: 0.05, get: s => s.env.nvme_hit, set: v => cmd({ cmd: "env", attr: "nvme_hit", value: v }), fmt: v => Math.round(v * 100) + "%" }),
      knob(f, { label: "Network storage (GB/s per node)", min: 0.5, max: 50, step: 0.5, get: s => s.env.net_bw, set: v => cmd({ cmd: "env", attr: "net_bw", value: v }), fmt: v => v + " GB/s" }),
      knob(f, { label: "Local NVMe (GB/s per node)", min: 2, max: 60, step: 1, get: s => s.env.nvme_bw, set: v => cmd({ cmd: "env", attr: "nvme_bw", value: v }), fmt: v => v + " GB/s" })];
    return st => {
      ups.forEach(u => u(st));
      const slow = st.active.filter(j => j.state === "running" && j.speed < 0.97 && j.where !== "cloud");
      $(".c", el).innerHTML = `<div class="kpis" style="margin-top:10px"><div class="kpi info"><div class="l">Effective read bandwidth</div><div class="v">${st.env.io_bw} GB/s</div><div class="s">per node</div></div>
        <div class="kpi ${slow.length ? "warn" : ""}"><div class="l">Jobs below full speed</div><div class="v">${slow.length}</div><div class="s">data stall, throttling, placement</div></div></div>
        <p class="hint">Demand: batch 1.0, long 0.5, interactive 0.05 GB/s per GPU. Lower the network bandwidth and cache hits to starve the data loaders.</p>`;
    };
  } },

  autoscaler: { title: "Autoscaler", build(el) {
    el.innerHTML = `<div class="row t"></div><div class="form f"></div><div class="c"></div>`;
    const f = $(".f", el), ups = [toggle($(".t", el), { label: "Enable queue-depth autoscaling", get: s => s.autoscaler.enabled, set: v => cmd({ cmd: "autoscaler", enabled: v }) }),
      knob(f, { label: "Min nodes", min: 1, max: 8, get: s => s.autoscaler.min_nodes, set: v => cmd({ cmd: "autoscaler", min_nodes: v }) }),
      knob(f, { label: "Scale up when queued − free ≥ (GPUs)", min: 1, max: 64, get: s => s.autoscaler.scale_up_gpus, set: v => cmd({ cmd: "autoscaler", scale_up_gpus: v }) }),
      knob(f, { label: "Spin-up delay", min: 0, max: 900, step: 30, get: s => s.autoscaler.spin_up, set: v => cmd({ cmd: "autoscaler", spin_up: v }), fmt: v => fmtT(v) }),
      knob(f, { label: "Power off after idle", min: 60, max: 3600, step: 60, get: s => s.autoscaler.idle_down, set: v => cmd({ cmd: "autoscaler", idle_down: v }), fmt: v => fmtT(v) })];
    return st => { ups.forEach(u => u(st)); const a = st.autoscaler;
      $(".c", el).innerHTML = `<p class="hint">Powered off: ${a.off.map(n => "n" + n).join(", ") || "none"} · booting: ${Object.entries(a.booting).map(([n, s]) => `n${n} (${fmtT(s)})`).join(", ") || "none"} · last action: ${esc(a.last)}</p>`; };
  } },

  ckpt: { title: "Checkpointing", build(el) {
    el.innerHTML = `<div class="row s"></div><div class="c"></div>`;
    const ups = [selectBox($(".s", el), { label: "Checkpoint mode", options: [["sync", "synchronous (pause while writing)"], ["async", "asynchronous (stage to host RAM)"]], get: s => s.env.ckpt_mode, set: v => cmd({ cmd: "env", attr: "ckpt_mode", value: v }) })];
    return st => { ups.forEach(u => u(st)); const p = st.params.find(x => x.key === "ckpt_interval"); const longs = st.active.filter(j => j.cls === "long" && j.state === "running");
      $(".c", el).innerHTML = `<div class="kpis" style="margin:10px 0"><div class="kpi info"><div class="l">Interval (Young's formula)</div><div class="v">${fmtT(p.value)}</div><div class="s">${p.auto ? "auto" : "manual"}</div></div>
        <div class="kpi ${st.kpis.lost_gpu_h > 5 ? "warn" : ""}"><div class="l">Lost work</div><div class="v">${st.kpis.lost_gpu_h.toFixed(1)}</div><div class="s">GPU-hours</div></div>
        <div class="kpi info"><div class="l">Long jobs running</div><div class="v">${longs.length}</div><div class="s">${longs.filter(j => j.ckn).length} checkpointing now</div></div></div>
        <table class="t"><thead><tr><th>Job</th><th>GPUs</th><th>Progress</th><th>Since checkpoint</th></tr></thead><tbody>${longs.map(j => `<tr><td>${j.id}</td><td>${j.g}</td><td>${j.prog}%</td><td>${j.ckpt !== null ? fmtT(j.ckpt) : ""}${j.ckn ? " 💾" : ""}</td></tr>`).join("")}</tbody></table>`; };
  } },

  ecc: { title: "HBM health — predictive maintenance", build(el) {
    el.innerHTML = `<div class="row t"></div><div class="c"></div>`;
    const ups = [toggle($(".t", el), { label: "Auto-retire GPUs predicted to fail within 1.5 h", get: s => s.env.auto_retire, set: v => cmd({ cmd: "flag", key: "auto_retire", on: v }) })];
    return st => { ups.forEach(u => u(st));
      $(".c", el).innerHTML = st.ecc.length ? `<table class="t"><thead><tr><th>GPU</th><th>Correctable ECC</th><th>Forecast to failure</th></tr></thead><tbody>${st.ecc.map(x => `<tr class="${x.hours < 1.5 ? "bad" : x.hours < 6 ? "warn" : ""}"><td>n${x.n}/${x.g}</td><td>${x.ecc}</td><td>${x.hours.toFixed(1)} h</td></tr>`).join("")}</tbody></table>`
        : `<p class="hint">No GPU shows a rising error trend. Click a GPU on a map and press <b>Start HBM degradation</b> (or use the fault panel) to watch the forecast converge.</p>`; };
  } },

  report: { title: "Summary report generator", build(el) {
    el.innerHTML = `<div class="row"><button class="btn primary gen">Generate report</button><a class="btn" href="/api/report?download=1">⬇ Download .md</a><a class="btn" href="/metrics" target="_blank">Prometheus /metrics</a><a class="btn" href="/api/dump">⬇ State dump (JSON)</a></div><pre class="r" style="white-space:pre-wrap;font-size:12px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:6px;padding:10px;max-height:360px;overflow:auto"></pre>`;
    $(".gen", el).onclick = async () => { $(".r", el).textContent = await (await fetch("/api/report")).text(); };
    return () => {};
  } },

  chaos: { title: "Stress presets & chaos schedule", build(el) {
    el.innerHTML = `<div class="row"><button class="btn" data-s="storm">🌪 Interactive storm (+80)</button><button class="btn" data-s="flood">📦 Batch flood (+120)</button><button class="btn danger" data-s="faults">💥 Failure storm (6 faults)</button></div>
      <div class="row t" style="margin-top:8px"></div><div class="form f"></div><div class="row k"></div><p class="hint c"></p>`;
    const ups = [toggle($(".t", el), { label: "Chaos schedule", get: s => s.chaos.enabled, set: v => cmd({ cmd: "chaos", enabled: v }) }),
      knob($(".f", el), { label: "Inject every", min: 60, max: 3600, step: 60, get: s => s.chaos.interval, set: v => cmd({ cmd: "chaos", interval: v }), fmt: v => fmtT(v) })];
    $(".k", el).innerHTML = ["ecc", "thermal", "link", "straggler", "hbm"].map(k => `<label class="switch"><input type="checkbox" data-kind="${k}"> ${k}</label>`).join("");
    $(".k", el).onchange = () => cmd({ cmd: "chaos", kinds: [...el.querySelectorAll("[data-kind]")].filter(c => c.checked).map(c => c.dataset.kind) });
    el.addEventListener("click", e => { const s = e.target.dataset.s; if (!s) return;
      if (s === "storm") cmd({ cmd: "burst", cls: "interactive", n: 80 }); else if (s === "flood") cmd({ cmd: "burst", cls: "batch", n: 120 });
      else for (let i = 0; i < 6; i++) cmd({ cmd: "fault", kind: ["ecc", "thermal", "straggler"][i % 3], node: Math.floor(Math.random() * ST.nodes.length), gpu: Math.floor(Math.random() * 8) }, true); });
    return st => { ups.forEach(u => u(st)); el.querySelectorAll("[data-kind]").forEach(c => { c.checked = st.chaos.kinds.includes(c.dataset.kind); });
      $(".c", el).textContent = `${st.chaos.injected} fault(s) injected by the schedule` + (st.chaos.enabled ? ` · next in ${fmtT(st.chaos.next_in || 0)}` : ""); };
  } },

  cloud: { title: "Cloud bursting & spot ticker", build(el) {
    el.innerHTML = `<div class="row t"></div><div class="form f"></div><div class="row k"></div><div class="c"></div>`;
    const f = $(".f", el), ups = [toggle($(".t", el), { label: "Burst waiting jobs to the cloud", get: s => s.cloud.enabled, set: v => cmd({ cmd: "cloud", enabled: v }) }),
      knob(f, { label: "Burst after waiting", min: 0, max: 1800, step: 10, get: s => s.cloud.threshold_wait, set: v => cmd({ cmd: "cloud", threshold_wait: v }), fmt: v => fmtT(v) }),
      knob(f, { label: "Max cloud GPUs", min: 0, max: 128, get: s => s.cloud.max_gpus, set: v => cmd({ cmd: "cloud", max_gpus: v }) }),
      knob(f, { label: "Egress / staging latency", min: 0, max: 600, step: 5, get: s => s.cloud.egress_s, set: v => cmd({ cmd: "cloud", egress_s: v }), fmt: v => v + " s" })];
    $(".k", el).innerHTML = CLASSES.map(c => `<label class="switch"><input type="checkbox" data-cls="${c}"> ${CL[c]}</label>`).join("");
    $(".k", el).onchange = () => cmd({ cmd: "cloud", classes: [...el.querySelectorAll("[data-cls]")].filter(c => c.checked).map(c => c.dataset.cls) });
    return st => { ups.forEach(u => u(st)); el.querySelectorAll("[data-cls]").forEach(c => { c.checked = st.cloud.classes.includes(c.dataset.cls); }); const cl = st.cloud;
      $(".c", el).innerHTML = `<div class="kpis" style="margin:10px 0"><div class="kpi info"><div class="l">Spot price</div><div class="v">$${cl.price.toFixed(2)}</div><div class="s">per GPU-hour</div></div>
        <div class="kpi info"><div class="l">Cloud GPUs in use</div><div class="v">${cl.used}</div><div class="s">${cl.bursts} bursts so far</div></div>
        <div class="kpi info"><div class="l">Cloud spend</div><div class="v">${money(cl.spent)}</div><div class="s">this session</div></div></div>` +
        Charts.line({ title: "Spot price ticker ($/GPU-h)", xlabel: "sim time (min)", series: [{ name: "spot", color: "#0d9488", points: cl.history.map(p => [p[0] / 60, p[1]]) }] }, width(el)); };
  } },

  canary: { title: "Driver canary rollout", build(el) {
    el.innerHTML = `<div class="row"><button class="btn primary" data-a="ok">▶ Start rollout</button><button class="btn danger" data-a="bad">▶ Start rollout with a faulty driver</button><button class="btn" data-a="reset">Reset</button></div><div class="c"></div>`;
    el.addEventListener("click", e => { const a = e.target.dataset.a; if (!a) return; cmd(a === "reset" ? { cmd: "canary", action: "reset" } : { cmd: "canary", action: "start", regression: a === "bad" }); });
    return st => { const c = st.canary;
      $(".c", el).innerHTML = `<p><b>${esc(c.current)} → ${esc(c.target)}</b> · status <span class="pill ${c.status === "done" ? "ok" : c.status.includes("roll") ? "bad" : c.status === "idle" ? "dark" : "info"}">${esc(c.status)}</span> ${esc(c.detail)}</p>
        <div class="progress"><div style="width:${c.progress}%"></div></div><p class="hint">${c.progress}% of nodes on ${esc(c.target)} · wave ${Math.max(0, c.wave + 1)}/${c.waves} (1 node → 25% → 50% → 100%; drain, reboot, soak 15 min, compare)</p>
        <div class="row">${c.versions.map((v, i) => `<span class="tag" style="background:${c.upgrading.includes(i) ? "#bae6fd" : v === c.target ? "#bbf7d0" : "#e2e8f0"}">n${i}: ${esc(v)}${c.upgrading.includes(i) ? " ⟳" : ""}</span>`).join("")}</div>`; };
  } },

  tee: { title: "Confidential computing & audit", build(el) {
    el.innerHTML = `<div class="row t"></div><p class="hint">TEE mode encrypts GPU memory traffic and interconnects: modelled as −3% compute, −5% more for multi-node jobs. Watch job speeds in the Jobs table.</p>
      <div class="row"><a class="btn" href="/api/audit">⬇ Immutable audit log (JSON Lines)</a><a class="btn" href="/api/dump">⬇ State snapshot</a></div>`;
    const ups = [toggle($(".t", el), { label: "TEE enclaves + encrypted NVLink/IB", get: s => s.env.tee, set: v => cmd({ cmd: "env", attr: "tee", value: v }) })];
    return st => ups.forEach(u => u(st));
  } },

  replay: { title: "Post-mortem timeline scrubber", build(el) {
    el.innerHTML = `<div class="row"><input type="range" class="sl" style="flex:1" min="0" max="1" step="15"><span class="tm clock" style="font-size:15px"></span><button class="btn pl">▶ play</button></div><div class="c"></div>`;
    const sl = $(".sl", el); let playing = null;
    const show = async () => { const r = await api(`/api/replay?t=${sl.value}`); $(".tm", el).textContent = r.clock || "";
      const cols = { i: CC.interactive, b: CC.batch, l: CC.long, x: "#fecaca", o: "#94a3b8", m: "#bae6fd", ".": "#e2e8f0" };
      $(".c", el).innerHTML = `<div class="kpis" style="margin:10px 0"><div class="kpi info"><div class="l">Utilisation</div><div class="v">${(r.util || 0).toFixed(0)}%</div></div><div class="kpi info"><div class="l">Interactive p95</div><div class="v">${(r.ip95 || 0).toFixed(0)}s</div></div><div class="kpi info"><div class="l">Long wait</div><div class="v">${((r.lw || 0) / 60).toFixed(0)}m</div></div></div>
        <div class="row" style="gap:10px">${(r.map || []).map((row, n) => `<div><div class="hint" style="margin:0">n${n}</div><div style="display:grid;grid-template-columns:repeat(4,16px);gap:2px">${[...row].map(ch => `<div style="width:16px;height:16px;border-radius:3px;background:${cols[ch]}"></div>`).join("")}</div></div>`).join("")}</div>
        <div class="log" style="margin-top:10px;max-height:220px">${(r.events || []).slice().reverse().map(e => `<div><span class="t">${fmtT(e.t)}</span><span class="src">${esc(e.src)}</span><span>${esc(e.msg)}</span></div>`).join("")}</div>`; };
    sl.oninput = show;
    $(".pl", el).onclick = () => { if (playing) { clearInterval(playing); playing = null; $(".pl", el).textContent = "▶ play"; return; }
      $(".pl", el).textContent = "⏸"; playing = setInterval(() => { if (+sl.value >= +sl.max) { clearInterval(playing); playing = null; $(".pl", el).textContent = "▶ play"; return; } sl.value = +sl.value + 60; show(); }, 150); };
    let init = false;
    return st => { if (!HIST.length) return; sl.min = HIST[0].t; sl.max = Math.max(st.t, HIST[HIST.length - 1].t); if (!init) { init = true; sl.value = sl.max; show(); } };
  } },

  trends: { title: "Trends", build(el) {
    return () => { el.querySelector(".c").innerHTML = HIST.length < 2 ? `<p class="hint">Trends appear once the clock runs.</p>` : `<div class="grid2">` +
      Charts.line({ title: "GPUs in use by class", xlabel: "sim time (min)", series: CLASSES.map(c => ({ name: CL[c], color: CC[c], points: HIST.map(x => [x.t / 60, x.used[c]]) })) }, 640) +
      Charts.line({ title: "Interactive p95 wait (s) vs target", xlabel: "sim time (min)", hlines: [{ y: ST.targets.interactive_p95, label: "target" }], series: [{ name: "p95 wait", color: CC.interactive, points: HIST.map(x => [x.t / 60, x.ip95]) }] }, 640) +
      Charts.line({ title: "Utilisation %", xlabel: "sim time (min)", series: [{ name: "util", color: "#2563eb", points: HIST.map(x => [x.t / 60, x.util]) }] }, 640) +
      Charts.line({ title: "Autopilot: headroom (GPUs) & preempt wait (s/10)", xlabel: "sim time (min)", series: [{ name: "headroom", color: "#7c3aed", points: HIST.map(x => [x.t / 60, x.params.reserve]) }, { name: "preempt wait /10", color: "#0d9488", points: HIST.map(x => [x.t / 60, x.params.preempt_wait / 10]) }] }, 640) + `</div>`; };
  }, html: `<div class="c"></div>` },
};

function panel(container, name) {
  const p = PANELS[name];
  const el = h(`<div class="panel" data-panel="${name}"><h4>${esc(p.title)}${p.sub ? ` <span class="sub">${esc(p.sub)}</span>` : ""}</h4><div class="pb">${p.html || ""}</div></div>`);
  container.appendChild(el);
  return p.build($(".pb", el));
}

// ------------------------------------------------------------------ model sections
function modelSection(container, mod, sec) {
  const el = h(`<div class="panel"><h4>${esc(sec.title)} <span class="sub">model</span></h4><div class="model"><div class="form ins"></div><div class="result"></div></div></div>`);
  container.appendChild(el);
  const form = $(".ins", el), res = $(".result", el), vals = {};
  sec.inputs.forEach(inp => {
    vals[inp.key] = inp.default;
    if (inp.kind === "range") {
      form.insertAdjacentHTML("beforeend", `<label title="${esc(inp.help)}">${esc(inp.label)}</label><input type="range" min="${inp.lo}" max="${inp.hi}" step="${inp.step}" value="${inp.default}" data-k="${inp.key}"><span class="val">${inp.default}</span>`);
    } else if (inp.kind === "select") {
      form.insertAdjacentHTML("beforeend", `<label>${esc(inp.label)}</label><select data-k="${inp.key}" style="grid-column: span 2">${inp.options.map(o => `<option value="${esc(o[0])}" ${String(o[0]) === String(inp.default) ? "selected" : ""}>${esc(o[1])}</option>`).join("")}</select>`);
    } else if (inp.kind === "check") {
      form.insertAdjacentHTML("beforeend", `<label>${esc(inp.label)}</label><input type="checkbox" data-k="${inp.key}" ${inp.default ? "checked" : ""}><span></span>`);
    }
  });
  let timer = null;
  const run = async () => {
    const q = new URLSearchParams(Object.entries(vals).map(([k, v]) => [k, typeof v === "boolean" ? (v ? "1" : "0") : v]));
    const r = await api(`/api/model/${mod.id}/${sec.id}?${q}`);
    if (r.error) { res.innerHTML = `<p class="alert critical">${esc(r.error)}</p>`; return; }
    const W = width(res);
    res.innerHTML = `<div class="kpis">${r.metrics.map(m => `<div class="kpi ${m.status === "ok" ? "" : m.status}"><div class="l">${esc(m.label)}</div><div class="v">${esc(m.value)}</div><div class="s">${esc(m.sub)}</div></div>`).join("")}</div>` +
      (r.charts || []).map(c => `<div style="margin-top:12px">${Charts.render(c, W)}</div>`).join("") +
      (r.tables || []).map(t => `<h5 style="margin:12px 0 6px">${esc(t.title)}</h5><table class="t"><thead><tr>${t.columns.map(c => `<th>${esc(c)}</th>`).join("")}</tr></thead><tbody>${t.rows.map(row => `<tr>${row.map(v => `<td>${esc(v)}</td>`).join("")}</tr>`).join("")}</tbody></table>`).join("") +
      (r.notes && r.notes.length ? `<ul class="notes">${r.notes.map(n => `<li>${esc(n)}</li>`).join("")}</ul>` : "");
  };
  form.addEventListener("input", e => {
    const t = e.target, k = t.dataset.k; if (!k) return;
    vals[k] = t.type === "checkbox" ? t.checked : t.type === "range" ? +t.value : t.value;
    if (t.type === "range") t.nextElementSibling.textContent = t.value;
    clearTimeout(timer); timer = setTimeout(run, 120);
  });
  form.addEventListener("change", e => { const t = e.target; if (t.tagName === "SELECT") { vals[t.dataset.k] = t.value; run(); } });
  run();
}

// ------------------------------------------------------------------ pages
function buildNav(active) {
  const nav = $("#nav");
  nav.innerHTML = `<a href="#/home" class="${active === "home" ? "active" : ""}">🏠 Storyboard</a><a href="#/live" class="${active === "live" ? "active" : ""}">⚡ Live cluster</a>
    <a href="#/arch" class="${active === "arch" ? "active" : ""}">🧭 Architecture & diagrams</a><a href="#/learn" class="${active === "learn" ? "active" : ""}">📘 Guided tour</a>` +
    REG.phases.map(p => `<div class="group">Phase ${p.n}</div>` + REG.modules.filter(m => m.phase === p.n).map(m =>
      `<a href="#/m/${m.id}" class="${active === m.id ? "active" : ""}"><span class="dot" style="background:${HEX[p.color]}"></span><span class="num">${String(m.build).padStart(2, "0")}</span>${esc(m.title.split(" & ")[0].split(" (")[0])}</a>`).join("")).join("");
}

function homePage() {
  return {
    mount(main) {
      main.innerHTML = `<div class="hero"><h2>GPU Cluster & Parallel OS Control Dashboard — Evolution Storyboard</h2>
        <p>Visual & architectural progression across 15 builds: from fundamental multiprocessing models to global AI infrastructure orchestration. Every card opens a working module — live controls on the agent-driven cluster and/or an interactive model.</p></div>
        <div class="panel" style="margin-top:14px"><h4>Live cluster at a glance <a class="btn" href="#/live" style="margin-left:auto">open ⚡</a></h4><div class="k"></div></div>` +
        REG.phases.map(p => `<div class="phase ${p.color}">PHASE ${p.n}: ${esc(p.title)} (Builds ${(p.n - 1) * 3 + 1}–${p.n * 3})</div><div class="cards">${REG.modules.filter(m => m.phase === p.n).map(m => `
          <div class="card click" onclick="location.hash='#/m/${m.id}'"><span class="badge ${p.color}">BUILD ${String(m.build).padStart(2, "0")} · ${esc(m.tag)}</span>
          <h3>${esc(m.title)}</h3><p class="desc">${esc(m.summary)}</p><div class="foot"><b>Interactive Controls:</b> ${esc(m.controls)}</div></div>`).join("")}</div>`).join("") +
        `<div class="takeaway" style="margin-top:24px"><b>Architectural takeaway:</b> modern GPU cluster orchestration unifies classic operating-system primitives — scheduling, memory hierarchy management and fault isolation — with distributed networking, thermodynamic limits and specialised machine-learning execution pipelines.</div>`;
    },
    update(st) { const k = $(".k"); if (k) k.innerHTML = kpiTiles(st); },
  };
}

function livePage() {
  let ups = [];
  return {
    mount(main) {
      main.innerHTML = `<div class="modhead"><span class="badge slate">LIVE CLUSTER</span><h2>Agent-driven GPU allocation — real time</h2>
        <p>The supervisor's feedback loop, class agents and node/facility agents allocate GPUs to interactive, batch and long-running work. Use the header to run, pause, change speed, switch scenario, timestamp and snapshot.</p></div>`;
      const top = h(`<div></div>`), g1 = h(`<div class="grid2"></div>`), g2 = h(`<div class="grid2"></div>`);
      main.append(top);
      ups.push(panel(top, "cluster"), panel(top, "lifecycle"), panel(top, "hierarchy"), panel(top, "queues"), panel(top, "jobs"));
      main.append(g1); ups.push(panel(g1, "events"), panel(g1, "alerts"));
      main.append(g2); ups.push(panel(g2, "params"), panel(g2, "algorithms"));
      const t = h(`<div></div>`); main.append(t); ups.push(panel(t, "trends"));
    },
    update(st) { ups.forEach(u => u && u(st)); },
  };
}

function modulePage(id) {
  const m = REG.modules.find(x => x.id === id), ph = REG.phases.find(p => p.n === m.phase);
  let ups = [];
  return {
    mount(main) {
      main.innerHTML = `<div class="modhead"><span class="badge ${ph.color}">BUILD ${String(m.build).padStart(2, "0")} · ${esc(m.tag)}</span><h2>${esc(m.title)}</h2><p>${esc(m.summary)}</p>
        <div class="foot"><b>Interactive Controls:</b> ${esc(m.controls)}</div></div>
        <details class="concepts" open><summary>Concepts & theory</summary><div class="body">${md(m.concepts)}</div>${m.refs.length ? `<div class="refs">Source: ${m.refs.map(r => `<a href="${esc(r.url)}" target="_blank" rel="noopener">${esc(r.title)}</a>`).join(" · ")}</div>` : ""}</details>`;
      if (m.live.length) {
        const live = h(`<div></div>`); main.append(live);
        if (!m.live.includes("cluster") && !m.live.includes("rack") && !m.live.includes("hierarchy")) live.insertAdjacentHTML("beforeend", `<div class="panel"><h4>Live cluster</h4><div class="kk"></div></div>`);
        const pairs = [];
        m.live.forEach(n => { if (["cluster", "rack", "hierarchy", "queues", "jobs", "trends", "lifecycle", "replay"].includes(n)) ups.push(panel(live, n)); else pairs.push(n); });
        if (pairs.length) { const g = h(`<div class="grid2"></div>`); live.append(g); pairs.forEach(n => ups.push(panel(g, n))); }
        ups.push(st => { const kk = $(".kk", main); if (kk) kk.innerHTML = kpiTiles(st); });
      }
      m.sections.forEach(s => modelSection(main, m, s));
      const nav = h(`<div class="row" style="justify-content:space-between;margin-top:10px"></div>`);
      const i = REG.modules.indexOf(m);
      nav.innerHTML = (i > 0 ? `<a class="btn" href="#/m/${REG.modules[i - 1].id}">← Build ${String(REG.modules[i - 1].build).padStart(2, "0")}</a>` : "<span></span>") +
        (i < REG.modules.length - 1 ? `<a class="btn" href="#/m/${REG.modules[i + 1].id}">Build ${String(REG.modules[i + 1].build).padStart(2, "0")} →</a>` : "");
      main.append(nav);
    },
    update(st) { ups.forEach(u => u && u(st)); },
  };
}

function archPage() {
  let hier = null;
  return {
    mount(main) {
      main.innerHTML = `<div class="modhead"><span class="badge slate">ARCHITECTURE</span><h2>Architecture & diagrams</h2><p>How the pieces fit: the agent hierarchy (live), the feedback loop, the job lifecycle, preemption, and the system/backends.</p></div>
        <div class="diagram"><h4>1 · Agent hierarchy (live — colours follow the cluster)</h4><div class="h"></div></div>
        <div class="diagram"><h4>2 · Supervisor feedback loop (every simulated minute)</h4>${STATIC_DIAGRAMS.loop()}</div>
        <div class="diagram"><h4>3 · Job lifecycle</h4>${STATIC_DIAGRAMS.lifecycle()}</div>
        <div class="diagram"><h4>4 · Preemption decision</h4>${STATIC_DIAGRAMS.preempt()}</div>
        <div class="diagram"><h4>5 · System architecture: front ends, controller, simulated and real backends</h4>${STATIC_DIAGRAMS.system()}</div>`;
      hier = $(".h", main);
    },
    update(st) { if (hier) hier.innerHTML = hierarchyDiagram(st); },
  };
}

const TOUR = [
  ["Read the storyboard", "#/home", "Each card is one build. Phases group them like the original storyboard; every card opens a working module."],
  ["Start the cluster", "#/live", "Press ▶ Run in the header (60× = one simulated minute per second). The GPU map colours GPUs by workload class; the KPI tiles turn amber/red when a target is missed."],
  ["Watch the agents decide", "#/live", "Open ‘Agent decisions & events’ and tick ‘decisions only’: every supervisor change is logged with its reason."],
  ["Control a job", "#/m/b02", "Click a GPU or a table row to select its job, then Suspend, Resume, Checkpoint, Protect, Allocate or Terminate it."],
  ["Learn the theory", "#/m/b01", "Build 01 simulates SMP / AMP / separate-supervisor OS models on UMA / NUMA / NORMA memory and Amdahl's law (LLNL tutorial)."],
  ["Break things", "#/m/b04", "Inject a thermal spike, an ECC error or a link drop and watch checkpoint recovery and the node agents."],
  ["Cap power, count money", "#/m/b05", "Move the TDP slider and fan curve; Build 06 shows $/hour and TFLOPS/W changing live."],
  ["Plan a training run", "#/m/b09", "Size DP × TP × PP: VRAM split, pipeline bubble and the 1F1B schedule."],
  ["Roll out a driver", "#/m/b12", "Start a rollout with a faulty driver and watch the canary detect it and roll back."],
  ["Post-mortem", "#/m/b15", "Scrub back through the timeline to see the GPU map and events at any moment."],
];

function learnPage() {
  return {
    mount(main) {
      main.innerHTML = `<div class="modhead"><span class="badge slate">GUIDED TOUR</span><h2>Learn the dashboard in 10 steps</h2><p>Follow the steps in order; each opens the right page.</p></div>
        <div class="cards">${TOUR.map((t, i) => `<div class="card click" onclick="location.hash='${t[1]}'"><span class="badge ${PHASE_COLOR[Math.min(5, Math.floor(i / 2) + 1)]}">STEP ${i + 1}</span><h3>${esc(t[0])}</h3><p class="desc">${esc(t[2])}</p><div class="foot"><b>Open:</b> ${esc(t[1].replace("#/", ""))}</div></div>`).join("")}</div>`;
    },
  };
}

function route() {
  // "#/m/b09?shot" hides the chrome so documentation screenshots show only the working area.
  const raw = location.hash || "#/home", shot = raw.endsWith("?shot");
  document.body.classList.toggle("shot", shot);
  const hash = shot ? raw.slice(0, -5) : raw, main = $("#main");
  let key = "home";
  if (hash.startsWith("#/m/") && REG.modules.find(m => m.id === hash.slice(4))) { key = hash.slice(4); page = modulePage(key); }
  else if (hash === "#/live") { key = "live"; page = livePage(); }
  else if (hash === "#/arch") { key = "arch"; page = archPage(); }
  else if (hash === "#/learn") { key = "learn"; page = learnPage(); }
  else page = homePage();
  buildNav(key);
  page.mount(main);
  window.scrollTo(0, 0);
  if (ST && page.update) page.update(ST);
}

(async function init() {
  REG = await api("/api/modules");
  window.addEventListener("hashchange", route);
  await poll();
  route();
  setInterval(poll, 900);
})();
