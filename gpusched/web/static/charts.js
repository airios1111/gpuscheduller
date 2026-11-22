/* Minimal SVG charts (no dependencies): line, bar, heat, gantt, grid, mig, gauge, sparkline. */
"use strict";
const Charts = (() => {
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const FONT = 'font-size="11" fill="#475569"';

  function fmt(v) {
    if (v === 0 || v === undefined || v === null || !isFinite(v)) return "0";
    const a = Math.abs(v);
    if (a >= 1e12) return (v / 2 ** 40).toFixed(0) + "T";
    if (a >= 1e9) return (v / 1e9).toFixed(a >= 1e10 ? 0 : 1) + "G";
    if (a >= 1e6) return (v / 1e6).toFixed(a >= 1e7 ? 0 : 1) + "M";
    if (a >= 1e4) return (v / 1e3).toFixed(0) + "k";
    if (a >= 100) return v.toFixed(0);
    if (a >= 1) return String(+v.toFixed(2));
    if (a >= 0.001) return String(+v.toFixed(4));
    return v.toExponential(0);
  }

  function ticksLin(lo, hi, n = 5) {
    const span = hi - lo || 1, step0 = span / n, mag = 10 ** Math.floor(Math.log10(step0)), err = step0 / mag;
    const step = (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1) * mag, out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9 * span; v += step) out.push(+v.toPrecision(12));
    return out;
  }

  function ticksLog(lo, hi) {
    const out = [];
    const e0 = Math.floor(Math.log10(lo)), e1 = Math.ceil(Math.log10(hi));
    const every = Math.max(1, Math.ceil((e1 - e0) / 7));
    for (let e = e0; e <= e1; e += every) { const v = 10 ** e; if (v >= lo * 0.999 && v <= hi * 1.001) out.push(v); }
    return out.length >= 2 ? out : [lo, hi];
  }

  function scale(lo, hi, a, b, log) {
    if (log) {
      const l0 = Math.log10(lo), l1 = Math.log10(hi);
      return v => a + (Math.log10(Math.max(v, 1e-300)) - l0) / ((l1 - l0) || 1) * (b - a);
    }
    return v => a + (v - lo) / ((hi - lo) || 1) * (b - a);
  }

  function hex(c) { return [1, 3, 5].map(i => parseInt(c.slice(i, i + 2), 16)); }
  function mix(a, b, t) {
    const x = hex(a), y = hex(b);
    return "#" + x.map((v, i) => Math.round(v + (y[i] - v) * Math.max(0, Math.min(1, t))).toString(16).padStart(2, "0")).join("");
  }
  function ramp(t, stops = ["#eff6ff", "#93c5fd", "#2563eb", "#1e3a8a"]) {
    t = Math.max(0, Math.min(1, t));
    const seg = t * (stops.length - 1), i = Math.min(Math.floor(seg), stops.length - 2);
    return mix(stops[i], stops[i + 1], seg - i);
  }
  const HEAT = ["#2563eb", "#22d3ee", "#facc15", "#f97316", "#dc2626"];

  function svg(W, H, body) {
    return `<svg class="chart" viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMinYMin meet" xmlns="http://www.w3.org/2000/svg">${body}</svg>`;
  }

  function title(t, W) { return t ? `<text x="8" y="16" font-size="13" font-weight="700" fill="#0f172a">${esc(t)}</text>` : ""; }

  function legendBlock(items, x, y) {
    return items.map((s, i) => {
      const yy = y + i * 16;
      const sw = s.marker ? `<circle cx="${x + 8}" cy="${yy - 4}" r="4" fill="${s.color}"/>`
        : s.box ? `<rect x="${x}" y="${yy - 9}" width="14" height="10" rx="2" fill="${s.color}"/>`
          : `<line x1="${x}" y1="${yy - 4}" x2="${x + 16}" y2="${yy - 4}" stroke="${s.color}" stroke-width="2.5" ${s.dash ? 'stroke-dasharray="5 3"' : ""}/>`;
      return sw + `<text x="${x + 22}" y="${yy}" ${FONT}>${esc(String(s.name).slice(0, 26))}</text>`;
    }).join("");
  }

  function line(spec, W = 660, H = 290) {
    const series = (spec.series || []).filter(s => s.points && s.points.length);
    const L = 58, R = series.length > 1 || (spec.vlines || []).length ? 168 : 22, T = 28, B = 40;
    let xs = [], ys = [];
    series.forEach(s => s.points.forEach(p => { xs.push(p[0]); ys.push(p[1]); }));
    (spec.vlines || []).forEach(v => xs.push(v.x));
    (spec.bands || []).forEach(b => { xs.push(b.x0); xs.push(b.x1); });
    if (spec.logx) xs = xs.filter(v => v > 0);
    if (spec.logy) ys = ys.filter(v => v > 0);
    if (!xs.length || !ys.length) return svg(W, 60, title(spec.title) + `<text x="8" y="44" ${FONT}>no data</text>`);
    let x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    if (!spec.logy) { y0 = Math.min(0, y0); y1 = y1 > 0 ? y1 * 1.08 : 1; } else { y0 /= 1.5; y1 *= 1.5; }
    if (x0 === x1) { x1 = x0 + 1; }
    const sx = scale(x0, x1, L, W - R, spec.logx), sy = scale(y0, y1, H - B, T, spec.logy);
    let g = title(spec.title);
    (spec.bands || []).forEach(b => {
      g += `<rect x="${sx(b.x0)}" y="${T}" width="${Math.max(1, sx(b.x1) - sx(b.x0))}" height="${H - B - T}" fill="${b.color || "#e0f2fe"}" opacity=".7"/>`;
      g += `<text x="${sx(b.x0) + 3}" y="${T + 12}" font-size="10" fill="#334155">${esc(b.label || "")}</text>`;
    });
    const xt = spec.logx ? ticksLog(x0, x1) : ticksLin(x0, x1), yt = spec.logy ? ticksLog(y0, y1) : ticksLin(y0, y1);
    yt.forEach(v => { g += `<line x1="${L}" x2="${W - R}" y1="${sy(v)}" y2="${sy(v)}" stroke="#e2e8f0"/><text x="${L - 6}" y="${sy(v) + 4}" text-anchor="end" ${FONT}>${fmt(v)}</text>`; });
    xt.forEach(v => { g += `<line x1="${sx(v)}" x2="${sx(v)}" y1="${T}" y2="${H - B}" stroke="#f1f5f9"/><text x="${sx(v)}" y="${H - B + 15}" text-anchor="middle" ${FONT}>${fmt(v)}</text>`; });
    g += `<rect x="${L}" y="${T}" width="${W - R - L}" height="${H - B - T}" fill="none" stroke="#cbd5e1"/>`;
    (spec.hlines || []).forEach(h => { g += `<line x1="${L}" x2="${W - R}" y1="${sy(h.y)}" y2="${sy(h.y)}" stroke="${h.color || "#dc2626"}" stroke-dasharray="5 4"/><text x="${W - R - 4}" y="${sy(h.y) - 4}" text-anchor="end" font-size="10" fill="${h.color || "#dc2626"}">${esc(h.label || "")}</text>`; });
    series.forEach(s => {
      const pts = s.points.filter(p => (!spec.logx || p[0] > 0) && (!spec.logy || p[1] > 0));
      if (s.marker) { pts.forEach(p => { g += `<circle cx="${sx(p[0])}" cy="${sy(p[1])}" r="5" fill="${s.color}" stroke="#fff" stroke-width="1.5"><title>${esc(s.name)}: ${fmt(p[1])}</title></circle>`; }); return; }
      const d = pts.map((p, i) => (i ? "L" : "M") + sx(p[0]).toFixed(1) + " " + sy(p[1]).toFixed(1)).join(" ");
      g += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width || 2.2}" ${s.dash ? 'stroke-dasharray="6 4"' : ""} stroke-linejoin="round"/>`;
    });
    (spec.vlines || []).forEach(v => {
      g += `<line x1="${sx(v.x)}" x2="${sx(v.x)}" y1="${T}" y2="${H - B}" stroke="#334155" stroke-dasharray="3 3"/><text x="${sx(v.x) + 3}" y="${H - B - 4}" font-size="10" fill="#334155">${esc(v.label || "")}</text>`;
    });
    if (spec.xlabel) g += `<text x="${(L + W - R) / 2}" y="${H - 6}" text-anchor="middle" ${FONT}>${esc(spec.xlabel)}</text>`;
    if (spec.ylabel) g += `<text transform="translate(13 ${(T + H - B) / 2}) rotate(-90)" text-anchor="middle" ${FONT}>${esc(spec.ylabel)}</text>`;
    if (R > 30) g += legendBlock(series, W - R + 12, T + 12);
    return svg(W, H, g);
  }

  function bar(spec, W = 660, H = 260) {
    const labels = spec.labels || [], series = spec.series || [];
    if (spec.horizontal) {
      const L = 190, R = series.length > 1 ? 150 : 40, T = 28, rowH = spec.stacked ? 34 : 24 * series.length + 6;
      H = T + labels.length * rowH + 30;
      let max = 0;
      labels.forEach((_, i) => { const tot = spec.stacked ? series.reduce((a, s) => a + s.values[i], 0) : Math.max(...series.map(s => s.values[i])); max = Math.max(max, tot); });
      if (spec.limit) max = Math.max(max, spec.limit);
      max = max * 1.08 || 1;
      const sx = scale(0, max, L, W - R, false);
      let g = title(spec.title);
      ticksLin(0, max).forEach(v => { g += `<line x1="${sx(v)}" x2="${sx(v)}" y1="${T}" y2="${H - 26}" stroke="#eef2f7"/><text x="${sx(v)}" y="${H - 12}" text-anchor="middle" ${FONT}>${fmt(v)}</text>`; });
      labels.forEach((lab, i) => {
        const y = T + i * rowH + 4;
        g += `<text x="${L - 8}" y="${y + (spec.stacked ? 17 : 14)}" text-anchor="end" ${FONT}>${esc(lab)}</text>`;
        let x = L;
        series.forEach((s, j) => {
          const v = s.values[i] || 0, w = sx(v) - L;
          if (spec.stacked) { g += `<rect x="${x}" y="${y}" width="${Math.max(0, w)}" height="24" fill="${s.color}"><title>${esc(s.name)}: ${fmt(v)}</title></rect>`; if (w > 34) g += `<text x="${x + w / 2}" y="${y + 16}" text-anchor="middle" font-size="10" fill="#fff">${fmt(v)}</text>`; x += w; }
          else { g += `<rect x="${L}" y="${y + j * 24}" width="${Math.max(1, w)}" height="18" rx="3" fill="${s.color}"/><text x="${L + w + 5}" y="${y + j * 24 + 13}" ${FONT}>${fmt(v)}${spec.unit ? " " + esc(spec.unit) : ""}</text>`; }
        });
      });
      if (spec.limit) g += `<line x1="${sx(spec.limit)}" x2="${sx(spec.limit)}" y1="${T - 4}" y2="${H - 26}" stroke="#dc2626" stroke-width="2" stroke-dasharray="5 3"/><text x="${sx(spec.limit) - 4}" y="${T - 6}" text-anchor="end" font-size="10" fill="#dc2626">limit ${fmt(spec.limit)}</text>`;
      if (series.length > 1) g += legendBlock(series.map(s => ({ ...s, box: true })), W - R + 12, T + 12);
      return svg(W, H, g);
    }
    const L = 56, R = series.length > 1 ? 150 : 20, T = 28, B = 58;
    const vals = series.flatMap(s => s.values).filter(v => !spec.logy || v > 0);
    let max = spec.stacked ? Math.max(...labels.map((_, i) => series.reduce((a, s) => a + s.values[i], 0))) : Math.max(...vals);
    let min = spec.logy ? Math.min(...vals) / 2 : 0;
    max = spec.logy ? max * 2 : max * 1.1 || 1;
    const sy = scale(min, max, H - B, T, spec.logy), bw = (W - L - R) / Math.max(1, labels.length);
    let g = title(spec.title);
    (spec.logy ? ticksLog(min, max) : ticksLin(min, max)).forEach(v => { g += `<line x1="${L}" x2="${W - R}" y1="${sy(v)}" y2="${sy(v)}" stroke="#e2e8f0"/><text x="${L - 6}" y="${sy(v) + 4}" text-anchor="end" ${FONT}>${fmt(v)}</text>`; });
    labels.forEach((lab, i) => {
      const x = L + i * bw;
      let cum = 0;
      series.forEach((s, j) => {
        const v = s.values[i] || 0;
        if (spec.stacked) { g += `<rect x="${x + bw * .18}" y="${sy(cum + v)}" width="${bw * .64}" height="${Math.max(0, sy(cum) - sy(cum + v))}" fill="${s.color}"><title>${esc(s.name)}: ${fmt(v)}</title></rect>`; cum += v; }
        else { const w = bw * .7 / series.length; g += `<rect x="${x + bw * .15 + j * w}" y="${sy(v)}" width="${w - 2}" height="${Math.max(0, H - B - sy(v))}" rx="2" fill="${s.color}"><title>${esc(s.name)}: ${fmt(v)}</title></rect>`; }
      });
      g += `<text transform="translate(${x + bw / 2} ${H - B + 14}) rotate(${labels.length > 6 ? 25 : 0})" text-anchor="${labels.length > 6 ? "start" : "middle"}" ${FONT}>${esc(lab)}</text>`;
    });
    if (series.length > 1) g += legendBlock(series.map(s => ({ ...s, box: true })), W - R + 12, T + 12);
    return svg(W, H, g);
  }

  function heat(spec, W = 660) {
    const rows = spec.rows, cols = spec.cols, vals = spec.values;
    const L = 80, T = 30, cw = Math.min(70, (W - L - 10) / cols.length), ch = 26, H = T + rows.length * ch + 26;
    const flat = vals.flat(), lo = spec.lo ?? Math.min(...flat), hi = spec.hi ?? Math.max(...flat);
    let g = title(spec.title);
    cols.forEach((c, j) => { g += `<text x="${L + j * cw + cw / 2}" y="${T - 4}" text-anchor="middle" ${FONT}>${esc(c)}</text>`; });
    rows.forEach((r, i) => {
      g += `<text x="${L - 6}" y="${T + i * ch + 17}" text-anchor="end" ${FONT}>${esc(r)}</text>`;
      cols.forEach((_, j) => {
        const v = vals[i][j], t = hi > lo ? (v - lo) / (hi - lo) : 0;
        g += `<rect x="${L + j * cw}" y="${T + i * ch}" width="${cw - 2}" height="${ch - 2}" rx="3" fill="${ramp(t, HEAT)}"/>`;
        g += `<text x="${L + j * cw + cw / 2 - 1}" y="${T + i * ch + 16}" text-anchor="middle" font-size="10" fill="${t > .55 ? "#fff" : "#0f172a"}">${fmt(v)}</text>`;
      });
    });
    g += `<text x="${L}" y="${H - 6}" ${FONT}>${fmt(lo)} ${esc(spec.unit || "")} → ${fmt(hi)} ${esc(spec.unit || "")}</text>`;
    return svg(W, H, g);
  }

  function gantt(spec, W = 660) {
    const lanes = spec.lanes || [], bars = spec.bars || [];
    const L = 150, R = 16, T = 28, lh = 26, H = T + lanes.length * lh + 34;
    const x0 = Math.min(0, ...bars.map(b => b.start)), x1 = Math.max(1, ...bars.map(b => b.end));
    const sx = scale(x0, x1, L, W - R, false);
    let g = title(spec.title);
    ticksLin(x0, x1).forEach(v => { g += `<line x1="${sx(v)}" x2="${sx(v)}" y1="${T}" y2="${H - 30}" stroke="#eef2f7"/><text x="${sx(v)}" y="${H - 16}" text-anchor="middle" ${FONT}>${fmt(v)}</text>`; });
    lanes.forEach((l, i) => { g += `<text x="${L - 8}" y="${T + i * lh + 17}" text-anchor="end" ${FONT}>${esc(l)}</text><line x1="${L}" x2="${W - R}" y1="${T + (i + 1) * lh}" y2="${T + (i + 1) * lh}" stroke="#f1f5f9"/>`; });
    bars.forEach(b => {
      const x = sx(b.start), w = Math.max(1, sx(b.end) - x);
      g += `<rect x="${x}" y="${T + b.lane * lh + 3}" width="${w}" height="${lh - 6}" rx="3" fill="${b.color}" stroke="#fff"><title>${esc(b.label)}: ${fmt(b.start)}–${fmt(b.end)}</title></rect>`;
      if (w > 7 * String(b.label).length) g += `<text x="${x + w / 2}" y="${T + b.lane * lh + 17}" text-anchor="middle" font-size="10" fill="#fff">${esc(b.label)}</text>`;
    });
    if (spec.xlabel) g += `<text x="${(L + W - R) / 2}" y="${H - 2}" text-anchor="middle" ${FONT}>${esc(spec.xlabel)}</text>`;
    return svg(W, H, g);
  }

  function grid(spec, W = 660) {
    const cells = spec.cells || [], cols = spec.cols || 8, cw = Math.min(78, (W - 16) / cols), ch = 44;
    const H = 30 + Math.ceil(cells.length / cols) * ch + 4;
    let g = title(spec.title);
    cells.forEach((c, i) => {
      const x = 8 + (i % cols) * cw, y = 26 + Math.floor(i / cols) * ch, t = (c.value - (spec.lo || 0)) / ((spec.hi || 100) - (spec.lo || 0));
      g += `<rect x="${x}" y="${y}" width="${cw - 4}" height="${ch - 4}" rx="5" fill="${ramp(t, ["#f1f5f9", "#93c5fd", "#2563eb", "#1e3a8a"])}"/>`;
      g += `<text x="${x + (cw - 4) / 2}" y="${y + 16}" text-anchor="middle" font-size="11" font-weight="700" fill="${t > .5 ? "#fff" : "#0f172a"}">${esc(c.label)}</text>`;
      g += `<text x="${x + (cw - 4) / 2}" y="${y + 31}" text-anchor="middle" font-size="9.5" fill="${t > .5 ? "#e2e8f0" : "#475569"}">${esc(c.sub || "")}</text>`;
    });
    return svg(W, H, g);
  }

  function mig(spec, W = 660) {
    const gpus = spec.gpus || [], L = 70, R = 70, sw = (W - L - R) / 8, rh = 40, H = 46 + gpus.length * rh;
    let g = title(spec.title);
    for (let s = 0; s < 8; s++) g += `<text x="${L + s * sw + sw / 2}" y="40" text-anchor="middle" ${FONT}>${s}</text>`;
    gpus.forEach((gp, i) => {
      const y = 46 + i * rh;
      g += `<text x="8" y="${y + 21}" font-size="12" font-weight="700" fill="#0f172a">${esc(gp.label)}</text>`;
      for (let s = 0; s < 8; s++) g += `<rect x="${L + s * sw}" y="${y}" width="${sw - 2}" height="${rh - 8}" rx="3" fill="#f1f5f9" stroke="#e2e8f0"/>`;
      gp.slices.forEach(sl => {
        g += `<rect x="${L + sl.start * sw + 2}" y="${y + 2}" width="${sl.size * sw - 6}" height="${rh - 12}" rx="4" fill="${sl.color}"/>`;
        g += `<text x="${L + (sl.start + sl.size / 2) * sw - 1}" y="${y + 20}" text-anchor="middle" font-size="11" font-weight="700" fill="#fff">${esc(sl.label)}</text>`;
      });
      g += `<text x="${W - 8}" y="${y + 21}" text-anchor="end" ${FONT}>${esc(gp.sub || "")}</text>`;
    });
    return svg(W, H, g);
  }

  function gauge(value, max, label, color = "#2563eb", unit = "") {
    const W = 160, H = 100, r = 58, cx = 80, cy = 78, t = Math.max(0, Math.min(1, value / (max || 1)));
    const arc = a => [cx + r * Math.cos(Math.PI * (1 - a)), cy - r * Math.sin(Math.PI * (1 - a))];
    const [x0, y0] = arc(0), [x1, y1] = arc(t), [x2, y2] = arc(1);
    let g = `<path d="M${x0} ${y0} A${r} ${r} 0 0 1 ${x2} ${y2}" fill="none" stroke="#e2e8f0" stroke-width="12" stroke-linecap="round"/>`;
    if (t > 0.001) g += `<path d="M${x0} ${y0} A${r} ${r} 0 0 1 ${x1} ${y1}" fill="none" stroke="${color}" stroke-width="12" stroke-linecap="round"/>`;
    g += `<text x="${cx}" y="${cy - 8}" text-anchor="middle" font-size="19" font-weight="700" fill="#0f172a">${esc(value >= 100 ? Math.round(value).toLocaleString() : (+value).toFixed(2))}</text>`;
    g += `<text x="${cx}" y="${cy + 10}" text-anchor="middle" font-size="10.5" fill="#64748b">${esc(unit)}</text>`;
    return `<div class="gauge">${svg(W, H, g)}<div class="gl">${esc(label)}</div></div>`;
  }

  function spark(points, color = "#2563eb", W = 160, H = 34) {
    if (!points || points.length < 2) return "";
    const xs = points.map(p => p[0]), ys = points.map(p => p[1]);
    const sx = scale(Math.min(...xs), Math.max(...xs), 2, W - 2), sy = scale(Math.min(0, ...ys), Math.max(...ys) || 1, H - 2, 2);
    return svg(W, H, `<path d="${points.map((p, i) => (i ? "L" : "M") + sx(p[0]).toFixed(1) + " " + sy(p[1]).toFixed(1)).join(" ")}" fill="none" stroke="${color}" stroke-width="1.8"/>`);
  }

  function render(spec, W) {
    switch (spec.type) {
      case "line": return line(spec, W);
      case "bar": return bar(spec, W);
      case "heat": return heat(spec, W);
      case "gantt": return gantt(spec, W);
      case "grid": return grid(spec, W);
      case "mig": return mig(spec, W);
      default: return `<pre>${esc(JSON.stringify(spec))}</pre>`;
    }
  }
  return { render, line, bar, heat, gantt, grid, mig, gauge, spark, ramp, HEAT, fmt, esc, mix };
})();
