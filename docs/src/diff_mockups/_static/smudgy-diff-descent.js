/* "Fit a map": move particles down the gradient of a map comparison.
 * Mounts into <div class="smudgy-diff-descent"></div>. */
(function () {
  "use strict";
  var D = window.SmudgyDiff, el = D.el, VIEW = 400, G = 40, N = 64, K = 12, LW = 340, LH = 130;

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
      var r = D.random(11), hidden = [], i;
      for (i = 0; i < N; i++) hidden.push(TARGETS[st.shape](i, r));
      m = hidden.map(function () { return 1 / N; });
      target = D.depositMap(hidden, m, K, G).map;
      top = Math.max.apply(null, target);
      pts = [];
      for (i = 0; i < N; i++) pts.push([0.25 + (i % 8 + 0.2 + 0.6 * r()) / 16, 0.25 + (Math.floor(i / 8) + 0.2 + 0.6 * r()) / 16]);
      history = []; mom = { t: 0, a: new Float64Array(3 * N), b: new Float64Array(3 * N) };
      evaluate(); history.push(now.loss);
      paint(targetCanvas, target);
    }
    function evaluate() { now = D.mapLoss(pts, m, K, G, target, st.freeze); }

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
    var shape = D.segments("target", [["ring", "Ring"], ["filament", "Filament"], ["clusters", "Clusters"]], function (v) { st.shape = v; stop(); start(); draw(); });
    var pos = D.checkbox("positions", function (v) { st.positions = v; draw(); });
    var wei = D.checkbox("weights", function (v) { st.weights = v; draw(); });
    var fre = D.checkbox("freeze_smoothing", function (v) { st.freeze = v; evaluate(); draw(); });
    var arr = D.checkbox("arrows", function (v) { st.arrows = v; draw(); });
    var play = el("button", { type: "button", "class": "smd-chip sdf-primary", onclick: function () { if (st.running) stop(); else go(); draw(); } });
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
    root.appendChild(el("div", { "class": "sdf-maps" }, [
      el("div", {}, [el("h4", { text: "Map of the particles" }), el("div", { "class": "sdf-stage sdf-map" }, [modelCanvas, svg])]),
      el("div", {}, [el("h4", { text: "Target" }), el("div", { "class": "sdf-stage sdf-map" }, [targetCanvas])])]));
    var chart = el("svg:svg", { viewBox: "0 0 " + LW + " " + LH, "class": "sdf-loss", role: "img" });
    var sSteps = el("b"), sLoss = el("b"), sRel = el("b"), code = D.codePanel("the same fit with PyTorch");
    root.appendChild(el("div", { "class": "sdf-lower" }, [
      el("div", {}, [el("span", { "class": "smd-label", text: "loss (log scale)" }), chart]),
      el("div", { "class": "sdf-side" }, [
        el("div", { "class": "smd-stats" }, [el("div", {}, [el("span", { text: "steps" }), sSteps]),
          el("div", {}, [el("span", { text: "loss" }), sLoss]), el("div", {}, [el("span", { text: "of the start" }), sRel])]),
        el("p", { "class": "smd-help" }, ["Arrows show the way down the gradient. ", el("b", { text: "Drag" }), " particles at any time, also while the fit runs."])])]));
    root.appendChild(el("div", { "class": "sdf-bottom" }, [code.node]));

    svg.addEventListener("pointerdown", function (e) {
      drag = D.hit(pts, D.pointer(svg, e), 0.04);
      if (drag >= 0) svg.setPointerCapture(e.pointerId);
    });
    svg.addEventListener("pointermove", function (e) {
      if (drag < 0) return;
      pts[drag] = D.pointer(svg, e);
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
        var c = D.viridisRGB(Math.min(1, map[i] / top));
        im.data.set([c[0], c[1], c[2], 255], 4 * i);
      }
      ctx.putImageData(im, 0, 0);
    }
    function draw() {
      shape.show(st.shape); pos.show(st.positions); wei.show(st.weights); fre.show(st.freeze); arr.show(st.arrows);
      play.textContent = st.running ? "Pause" : "Run the fit";
      paint(modelCanvas, now.map);
      D.clear(svg);
      var most = Math.max.apply(null, now.positions.map(function (g) { return Math.hypot(g[0], g[1]); }).concat(1e-12));
      pts.forEach(function (p, i) {
        svg.appendChild(el("svg:circle", { cx: p[0] * VIEW, cy: p[1] * VIEW, r: 1.5 + 2.2 * Math.sqrt(m[i] * N), style: "fill:#ff5a5a" }));
        var g = now.positions[i], a = st.arrows && st.positions && D.arrow(p[0] * VIEW, p[1] * VIEW, -g[0] / most * 40, -g[1] / most * 40, "sdf-arrow-light");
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
      D.clear(chart);
      var logs = history.map(function (v) { return Math.log10(Math.max(v, 1e-12)); });
      var hi = Math.ceil(Math.max.apply(null, logs)), lo = Math.min(hi - 2, Math.floor(Math.min.apply(null, logs)));
      var n = Math.max(50, history.length - 1), left = 38, bottom = LH - 18;
      function Y(v) { return 8 + (hi - v) / (hi - lo) * (bottom - 8); }
      for (var d = lo; d <= hi; d++) {
        chart.appendChild(el("svg:line", { x1: left, x2: LW - 6, y1: Y(d), y2: Y(d), "class": "sdf-axis" }));
        chart.appendChild(el("svg:text", { x: left - 6, y: Y(d) + 4, "text-anchor": "end", text: d < 0 ? "1e\u2212" + -d : "1e" + d }));
      }
      chart.appendChild(el("svg:text", { x: left, y: LH - 3, text: "0" }));
      chart.appendChild(el("svg:text", { x: LW - 6, y: LH - 3, "text-anchor": "end", text: n + " steps" }));
      function X(i) { return left + i / n * (LW - 6 - left); }
      chart.appendChild(el("svg:path", { "class": "sdf-curve", d: logs.map(function (v, i) { return (i ? "L" : "M") + X(i).toFixed(1) + "," + Y(v).toFixed(1); }).join("") }));
      chart.appendChild(el("svg:circle", { "class": "sdf-now", cx: X(logs.length - 1), cy: Y(logs[logs.length - 1]), r: 4.5 }));
      chart.setAttribute("aria-label", "Loss after " + (history.length - 1) + " steps: " + now.loss.toPrecision(3));
    }

    start(); draw();
  }
  D.mountAll(".smudgy-diff-descent", mount);
})();
