/* smudgy fit demo: gradient descent on the particles of a deposited map.
 *
 * Mounts into every <div class="smudgy-fit-demo"></div> on a page. Particles
 * start in the middle and move, with Adam, down the gradient of the mean
 * squared difference between their map and a target. They can be dragged at
 * any time.
 *
 * The maths follows smudgy.diff.deposit for the isotropic structure and the
 * Wendland C4 kernel in 2D, with hand-written adjoints: h is the distance to
 * the K-th neighbour (self included), the kernel ends at 2 h, the gradient
 * includes h and treats the neighbours as constant. Kernels are sampled at
 * cell centres and cut at the edges of the map; smudgy integrates them over
 * the cells and keeps the mass of kernels that cross an edge.
 */
(function () {
  "use strict";
  var VIEW = 400, G = 40, N = 64, K = 12, LW = 340, LH = 130; // G cells per axis, N particles, K neighbours

  /* 2D profile of support 1 as a function of u^2: [W, dW/d(u^2)] */
  function wendlandC4(u2) {
    var u = Math.sqrt(u2), t = 1 - u, t5 = Math.pow(t, 5), c = 9 / Math.PI;
    return [c * t5 * t * (1 + 6 * u + 35 / 3 * u2), -c * 28 / 3 * (1 + 5 * u) * t5];
  }

  function nearest(pts, q, K, self) { // self: index of the point itself, comes first
    var d = pts.map(function (p, j) {
      var dx = p[0] - q[0], dy = p[1] - q[1];
      return { j: j, r2: j === self ? -1 : dx * dx + dy * dy };
    });
    d.sort(function (a, b) { return a.r2 - b.r2; });
    return d.slice(0, Math.min(K, d.length)).map(function (o) { return o.j; });
  }

  // h is the kernel radius here, twice the smoothing length
  function depositMap(pts, m, K, g) {
    var W = wendlandC4, map = new Float64Array(g * g), h = [], last = [];
    pts.forEach(function (p, j) {
      var nb = nearest(pts, p, K, j), k = nb[nb.length - 1];
      last[j] = k; h[j] = Math.max(2 * Math.hypot(pts[k][0] - p[0], pts[k][1] - p[1]), 1e-6);
      cells(p, h[j], g, function (c, u2) { map[c] += m[j] * W(u2)[0] / (h[j] * h[j]); });
    });
    return { map: map, h: h, last: last };
  }
  function cells(p, h, g, visit) {
    var x0 = Math.max(0, Math.floor((p[0] - h) * g)), x1 = Math.min(g - 1, Math.floor((p[0] + h) * g));
    var y0 = Math.max(0, Math.floor((p[1] - h) * g)), y1 = Math.min(g - 1, Math.floor((p[1] + h) * g));
    for (var y = y0; y <= y1; y++) for (var x = x0; x <= x1; x++) {
      var dx = (x + 0.5) / g - p[0], dy = (y + 0.5) / g - p[1], u2 = (dx * dx + dy * dy) / (h * h);
      if (u2 < 1) visit(y * g + x, u2, dx, dy);
    }
  }
  /* Gradients of L = mean((map - target)^2) */
  function mapLoss(pts, m, K, g, target, freezeSmoothing) {
    var W = wendlandC4, d = depositMap(pts, m, K, g), loss = 0, n = g * g;
    var cot = d.map.map(function (v, c) { var r = v - target[c]; loss += r * r / n; return 2 * r / n; });
    var gp = pts.map(function () { return [0, 0]; }), gm = pts.map(function () { return 0; });
    pts.forEach(function (p, j) {
      var h2 = d.h[j] * d.h[j], gh = 0;
      cells(p, d.h[j], g, function (c, u2, dx, dy) {
        var w = W(u2), a = cot[c] / h2;
        gm[j] += a * w[0];
        gp[j][0] -= a * m[j] * w[1] * 2 * dx / h2;
        gp[j][1] -= a * m[j] * w[1] * 2 * dy / h2;
        gh -= 2 * a * m[j] * (w[0] + w[1] * u2) / d.h[j];
      });
      if (freezeSmoothing) return;
      var k = d.last[j];
      for (var a = 0; a < 2; a++) {
        var e = 4 * gh * (pts[k][a] - p[a]) / d.h[j]; // h = 2 |x_k - x_j|
        gp[k][a] += e; gp[j][a] -= e;
      }
    });
    return { loss: loss, map: d.map, h: d.h, positions: gp, weights: gm };
  }

  function random(seed) { return function () { seed = (seed * 16807) % 2147483647; return seed / 2147483647; }; }

  var VIRIDIS = [[68, 1, 84], [71, 45, 123], [59, 82, 139], [44, 114, 142], [33, 145, 140],
    [40, 174, 128], [94, 201, 98], [173, 220, 48], [253, 231, 37]];
  function viridisRGB(t) {
    var z = 8 * t, k = Math.min(7, Math.floor(z)), f = z - k;
    return [0, 1, 2].map(function (c) { return Math.round(VIRIDIS[k][c] + f * (VIRIDIS[k + 1][c] - VIRIDIS[k][c])); });
  }

  function el(tag, attrs, children) {
    var svg = tag.indexOf("svg:") === 0;
    var e = svg ? document.createElementNS("http://www.w3.org/2000/svg", tag.slice(4)) : document.createElement(tag);
    Object.keys(attrs || {}).forEach(function (k) {
      if (k === "text") e.textContent = attrs[k];
      else if (k.indexOf("on") === 0) e.addEventListener(k.slice(2), attrs[k]);
      else e.setAttribute(k, attrs[k]);
    });
    (children || []).forEach(function (c) { if (c) e.appendChild(typeof c === "string" ? document.createTextNode(c) : c); });
    return e;
  }
  function clear(e) { while (e.firstChild) e.removeChild(e.firstChild); }

  /* Segmented buttons. options: [[value, label], ...] */
  function segments(label, options, onpick) {
    var btns = options.map(function (o) {
      return el("button", { type: "button", "class": "smd-seg", "aria-pressed": "false", text: o[1],
        onclick: function () { onpick(o[0]); } });
    });
    return {
      node: el("div", { "class": "smd-field", role: "group", "aria-label": label }, [
        el("span", { "class": "smd-label", text: label }), el("div", { "class": "smd-segs" }, btns)]),
      show: function (value) {
        btns.forEach(function (b, i) {
          b.setAttribute("aria-pressed", String(options[i][0] === value));
        });
      }
    };
  }
  function checkbox(label, onchange) {
    var input = el("input", { type: "checkbox", onchange: function () { onchange(input.checked); } });
    return { node: el("label", {}, [input, " " + label]), show: function (v) { input.checked = v; } };
  }

  /* Code panel; Pygments classes, so the colours of the site apply. */
  function codePanel(title) {
    var pre = el("pre"), text = "", copy = el("button", { type: "button", "class": "smd-copy", text: "Copy", onclick: function () {
      if (navigator.clipboard) navigator.clipboard.writeText(text).then(function () {
        copy.textContent = "Copied";
        setTimeout(function () { copy.textContent = "Copy"; }, 1500);
      }, function () {});
    } });
    return {
      node: el("div", { "class": "smd-code" }, [
        el("div", { "class": "smd-code-head" }, [el("span", { text: title }), copy]),
        el("section", { "class": "highlight smd-hl notranslate" }, [pre])]),
      show: function (lines) {
        text = lines.join("\n") + "\n";
        clear(pre);
        var re = /(#.*$)|("[^"]*")|(\b(?:import|as|for|in|None|True|False)\b)|(\b\d[\d_.]*\b)/gm, last = 0, m;
        while ((m = re.exec(text))) {
          pre.appendChild(document.createTextNode(text.slice(last, m.index)));
          pre.appendChild(el("span", { "class": m[1] ? "c1" : m[2] ? "s2" : m[3] ? "k" : "mi", text: m[0] }));
          last = re.lastIndex;
        }
        pre.appendChild(document.createTextNode(text.slice(last)));
      }
    };
  }

  function pointer(svg, e) {
    var r = svg.getBoundingClientRect(), c = function (v) { return Math.min(1, Math.max(0, v)); };
    return [c((e.clientX - r.left) / r.width), c((e.clientY - r.top) / r.height)];
  }
  function hit(pts, q, radius) {
    var best = -1, d = radius;
    pts.forEach(function (p, i) { var r = Math.hypot(p[0] - q[0], p[1] - q[1]); if (r < d) { d = r; best = i; } });
    return best;
  }
  function arrow(x, y, dx, dy, cls) { // SVG units; head scales with short arrows
    var L = Math.hypot(dx, dy);
    if (L < 1.5) return null;
    var ux = dx / L, uy = dy / L, hd = Math.min(7, 0.6 * L), bx = x + dx - ux * hd, by = y + dy - uy * hd, w = 0.5 * hd;
    return el("svg:path", { "class": cls, d: "M" + [x, y] + "L" + [bx, by] + "M" + [x + dx, y + dy] +
      "L" + [bx - uy * w, by + ux * w] + "L" + [bx + uy * w, by - ux * w] + "Z" });
  }

  var TARGETS = {
    ring: function (i, r) { var a = 2 * Math.PI * i / N, d = 0.27 + 0.03 * (r() - 0.5); return [0.5 + d * Math.cos(a), 0.5 + d * Math.sin(a)]; },
    filament: function (i, r) { var t = i / (N - 1); return [0.12 + 0.76 * t, 0.5 + 0.2 * Math.sin(6.5 * t) + 0.04 * (r() - 0.5)]; },
    clusters: function (i, r) {
      var c = [[0.3, 0.32, 0.12], [0.7, 0.4, 0.09], [0.45, 0.75, 0.1]][i % 3], a = 2 * Math.PI * r(), d = c[2] * Math.sqrt(r());
      return [c[0] + d * Math.cos(a), c[1] + d * Math.sin(a)];
    }
  };

  function mount(root) {
    var st = { shape: "ring", positions: true, weights: false, freeze: false, arrows: true, running: false };
    var pts, m, target, top, history, mom, now, drag = -1, frame = 0;

    function start() {
      var r = random(11), hidden = [], i;
      for (i = 0; i < N; i++) hidden.push(TARGETS[st.shape](i, r));
      m = hidden.map(function () { return 1 / N; });
      target = depositMap(hidden, m, K, G).map;
      top = Math.max.apply(null, target);
      pts = [];
      for (i = 0; i < N; i++) pts.push([0.25 + (i % 8 + 0.2 + 0.6 * r()) / 16, 0.25 + (Math.floor(i / 8) + 0.2 + 0.6 * r()) / 16]);
      history = []; mom = { t: 0, a: new Float64Array(3 * N), b: new Float64Array(3 * N) };
      evaluate(); history.push(now.loss);
      paint(targetCanvas, target);
    }
    function evaluate() { now = mapLoss(pts, m, K, G, target, st.freeze); }

    /* one step of Adam */
    function step() {
      var g = new Float64Array(3 * N), i;
      for (i = 0; i < N; i++) { g[3 * i] = now.positions[i][0]; g[3 * i + 1] = now.positions[i][1]; g[3 * i + 2] = now.weights[i]; }
      mom.t++;
      function move(k, rate) {
        mom.a[k] = 0.9 * mom.a[k] + 0.1 * g[k];
        mom.b[k] = 0.99 * mom.b[k] + 0.01 * g[k] * g[k];
        return rate * (mom.a[k] / (1 - Math.pow(0.9, mom.t))) / (Math.sqrt(mom.b[k] / (1 - Math.pow(0.99, mom.t))) + 1e-12);
      }
      for (i = 0; i < N; i++) {
        if (st.positions && i !== drag) {
          pts[i][0] = Math.min(1, Math.max(0, pts[i][0] - move(3 * i, 0.004)));
          pts[i][1] = Math.min(1, Math.max(0, pts[i][1] - move(3 * i + 1, 0.004)));
        }
        if (st.weights) m[i] = Math.max(0, m[i] - move(3 * i + 2, 0.02 / N));
      }
      evaluate(); history.push(now.loss);
    }

    // ---- controls ----
    var shape = segments("target", [["ring", "Ring"], ["filament", "Filament"], ["clusters", "Clusters"]], function (v) { st.shape = v; stop(); start(); draw(); });
    var pos = checkbox("positions", function (v) { st.positions = v; draw(); });
    var wei = checkbox("weights", function (v) { st.weights = v; draw(); });
    var fre = checkbox("freeze_smoothing", function (v) { st.freeze = v; evaluate(); draw(); });
    var arr = checkbox("arrows", function (v) { st.arrows = v; draw(); });
    var play = el("button", { type: "button", "class": "smd-chip smf-primary", onclick: function () { if (st.running) stop(); else go(); draw(); } });
    root.appendChild(el("div", { "class": "smd-controls" }, [shape.node,
      el("div", { "class": "smd-field" }, [el("span", { "class": "smd-label", text: "inputs to fit" }), el("div", { "class": "smd-checks" }, [pos.node, wei.node])]),
      el("div", { "class": "smd-field" }, [el("span", { "class": "smd-label", text: "options" }), el("div", { "class": "smd-checks" }, [fre.node, arr.node])]),
      el("div", { "class": "smd-chips" }, [play,
        el("button", { type: "button", "class": "smd-chip", text: "Step", onclick: function () { stop(); step(); draw(); } }),
        el("button", { type: "button", "class": "smd-chip", text: "Restart", onclick: function () { stop(); start(); draw(); } })])]));

    // ---- maps ----
    var modelCanvas = el("canvas", { "class": "smd-field-img", width: G, height: G, "aria-hidden": "true" });
    var targetCanvas = el("canvas", { "class": "smd-field-img", width: G, height: G, role: "img", "aria-label": "Target map" });
    var svg = el("svg:svg", { viewBox: "0 0 400 400", "class": "smd-svg", role: "img", "aria-label": "Particles and their gradients on the map they produce" });
    svg.style.cursor = "grab";
    root.appendChild(el("div", { "class": "smf-maps" }, [
      el("div", {}, [el("div", { "class": "smf-title", text: "Map of the particles" }), el("div", { "class": "smf-stage" }, [modelCanvas, svg])]),
      el("div", {}, [el("div", { "class": "smf-title", text: "Target" }), el("div", { "class": "smf-stage" }, [targetCanvas])])]));
    var chart = el("svg:svg", { viewBox: "0 0 " + LW + " " + LH, "class": "smf-loss", role: "img" });
    var sSteps = el("b"), sLoss = el("b"), sRel = el("b"), code = codePanel("the same fit with PyTorch");
    root.appendChild(el("div", { "class": "smf-lower" }, [
      el("div", {}, [el("span", { "class": "smd-label", text: "loss (log scale)" }), chart]),
      el("div", { "class": "smf-side" }, [
        el("div", { "class": "smd-stats" }, [el("div", {}, [el("span", { text: "steps" }), sSteps]),
          el("div", {}, [el("span", { text: "loss" }), sLoss]), el("div", {}, [el("span", { text: "of the start" }), sRel])]),
        el("p", { "class": "smd-help" }, ["Arrows show the way down the gradient. ", el("b", { text: "Drag" }), " particles at any time, also while the fit runs."])])]));
    root.appendChild(el("div", { "class": "smf-bottom" }, [code.node]));

    svg.addEventListener("pointerdown", function (e) {
      drag = hit(pts, pointer(svg, e), 0.04);
      if (drag >= 0) svg.setPointerCapture(e.pointerId);
    });
    svg.addEventListener("pointermove", function (e) {
      if (drag < 0) return;
      pts[drag] = pointer(svg, e);
      evaluate(); if (!st.running) draw();
    });
    ["pointerup", "pointercancel"].forEach(function (n) { svg.addEventListener(n, function () { drag = -1; }); });

    function go() { st.running = true; frame = requestAnimationFrame(tick); }
    function stop() { st.running = false; cancelAnimationFrame(frame); }
    function tick() {
      if (!st.running) return;
      step();
      if (history.length > 1500) stop();
      draw();
      if (st.running) frame = requestAnimationFrame(tick);
    }

    // ---- render ----
    function paint(canvas, map) {
      var ctx = canvas.getContext("2d"), im = ctx.createImageData(G, G);
      for (var i = 0; i < map.length; i++) {
        var c = viridisRGB(Math.min(1, map[i] / top));
        im.data.set([c[0], c[1], c[2], 255], 4 * i);
      }
      ctx.putImageData(im, 0, 0);
    }
    function draw() {
      shape.show(st.shape); pos.show(st.positions); wei.show(st.weights); fre.show(st.freeze); arr.show(st.arrows);
      play.textContent = st.running ? "Pause" : "Run the fit";
      paint(modelCanvas, now.map);
      clear(svg);
      var most = Math.max.apply(null, now.positions.map(function (g) { return Math.hypot(g[0], g[1]); }).concat(1e-12));
      pts.forEach(function (p, i) {
        svg.appendChild(el("svg:circle", { cx: p[0] * VIEW, cy: p[1] * VIEW, r: 1.5 + 2.2 * Math.sqrt(m[i] * N), "class": "smf-dot" }));
        var g = now.positions[i], a = st.arrows && st.positions && arrow(p[0] * VIEW, p[1] * VIEW, -g[0] / most * 40, -g[1] / most * 40, "smf-arrow");
        if (a) svg.appendChild(a);
      });
      var steps = history.length - 1, rel = now.loss / history[0];
      sSteps.textContent = steps; sLoss.textContent = now.loss.toPrecision(3); sRel.textContent = (100 * rel).toPrecision(3) + " %";
      loss();
      code.show(["import torch", "import smudgy.diff.torch as st", "",
        "optimizer = torch.optim.Adam([" + (["positions", "weights"].filter(function (k) { return st[k]; }).join(", ") || "...") + "], lr=0.004)",
        "for step in range(300):", "    optimizer.zero_grad()",
        "    density = st.deposit(positions, weights, gridnums=" + G + ", extent=[[0, 1], [0, 1]],",
        "                         num_neighbors=" + K + ",",
        "                         structure=\"isotropic\", kernel_name=\"wendland_c4\"" + (st.freeze ? "," : ")"),
        ].concat(st.freeze ? ["                         freeze_smoothing=True)"] : [],
        ["    ((density - target)**2).mean().backward()", "    optimizer.step()"]));
    }
    function loss() {
      clear(chart);
      var logs = history.map(function (v) { return Math.log10(Math.max(v, 1e-12)); });
      var hi = Math.ceil(Math.max.apply(null, logs)), lo = Math.min(hi - 2, Math.floor(Math.min.apply(null, logs)));
      var n = Math.max(50, history.length - 1), left = 38, bottom = LH - 18;
      function Y(v) { return 8 + (hi - v) / (hi - lo) * (bottom - 8); }
      for (var d = lo; d <= hi; d++) {
        chart.appendChild(el("svg:line", { x1: left, x2: LW - 6, y1: Y(d), y2: Y(d), "class": "smf-axis" }));
        chart.appendChild(el("svg:text", { x: left - 6, y: Y(d) + 4, "text-anchor": "end", text: d < 0 ? "1e\u2212" + -d : "1e" + d }));
      }
      chart.appendChild(el("svg:text", { x: left, y: LH - 3, text: "0" }));
      chart.appendChild(el("svg:text", { x: LW - 6, y: LH - 3, "text-anchor": "end", text: n + " steps" }));
      function X(i) { return left + i / n * (LW - 6 - left); }
      chart.appendChild(el("svg:path", { "class": "smf-curve", d: logs.map(function (v, i) { return (i ? "L" : "M") + X(i).toFixed(1) + "," + Y(v).toFixed(1); }).join("") }));
      chart.appendChild(el("svg:circle", { "class": "smf-now", cx: X(logs.length - 1), cy: Y(logs[logs.length - 1]), r: 4.5 }));
      chart.setAttribute("aria-label", "Loss after " + (history.length - 1) + " steps: " + now.loss.toPrecision(3));
    }

    start(); draw();
  }
  function init() {
    document.querySelectorAll(".smudgy-fit-demo:not([data-mounted])").forEach(function (root) {
      root.setAttribute("data-mounted", "");
      mount(root);
    });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
