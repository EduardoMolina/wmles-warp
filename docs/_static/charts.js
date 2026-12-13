// Hover read-out of the charts of _ext/charts.py: crosshair at the nearest data abscissa.
document.addEventListener("DOMContentLoaded", () => {
  for (const plot of document.querySelectorAll(".chart-plot")) {
    const d = JSON.parse(plot.dataset.chart);
    const svg = plot.querySelector("svg");
    const cross = plot.querySelector(".cross");
    const tip = plot.querySelector(".chart-tip");
    const hide = () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); };
    svg.addEventListener("pointerleave", hide);
    svg.addEventListener("pointermove", (e) => {
      const r = svg.getBoundingClientRect();
      const x = ((e.clientX - r.left) / r.width) * d.w;
      if (x < d.box[0] - 10 || x > d.box[1] + 10) return hide();
      let best = null;
      for (const s of d.series) for (const p of s.pts)
        if (best === null || Math.abs(p[0] - x) < Math.abs(best[0] - x)) best = p;
      cross.setAttribute("x1", best[0]);
      cross.setAttribute("x2", best[0]);
      cross.setAttribute("visibility", "visible");
      tip.replaceChildren();
      const head = document.createElement("div");
      head.textContent = `${d.x}: ${best[2]}`;
      tip.append(head);
      for (const s of d.series) {
        const p = s.pts.find((q) => Math.abs(q[0] - best[0]) < 0.06);
        if (!p) continue;
        const row = document.createElement("div");
        const key = document.createElement("i");
        key.className = `s${s.slot}`;
        row.append(key, `${s.name}: ${p[3]}`);
        tip.append(row);
      }
      tip.hidden = false;
      const px = (best[0] / d.w) * r.width;
      tip.style.left = `${px > r.width * 0.55 ? px - tip.offsetWidth - 12 : px + 12}px`;
      tip.style.top = "12px";
    });
  }
});
