/* "Turn the knobs": one panel per input of an interpolation. Each shows the
 * result as a function of that input and the tangent given by the gradient.
 * Mounts into <div class="smudgy-diff-knobs"></div>. */
(function () {
  "use strict";
  var D = window.SmudgyDiff, el = D.el, VIEW = 400, W = 200, H = 96, PAD = 6, SAMPLES = 60;

  /* y grows upwards for the reader, downwards on screen: flip = true */
  var KNOBS = [
    { id: "x", title: "position x", sym: "\u2202f/\u2202x\u2C7C", at: function (s, j) { return [s.pts[j], 0]; }, span: 0.15 },
    { id: "y", title: "position y", sym: "\u2202f/\u2202y\u2C7C", at: function (s, j) { return [s.pts[j], 1]; }, span: 0.15, flip: true },
    { id: "m", title: "weight", sym: "\u2202f/\u2202m\u2C7C", at: function (s, j) { return [s.m, j]; }, range: [0.05, 3] },
    { id: "f", title: "field value", sym: "\u2202f/\u2202f\u2C7C", at: function (s, j) { return [s.f, j]; }, range: [-1, 2] },
    { id: "s", title: "smoothing \u00D7", sym: "\u2202f/\u2202s\u2C7C", at: function (s, j) { return [s.size, j]; }, range: [0.5, 2] },
    { id: "qx", title: "query x", sym: "\u2202f/\u2202x", at: function (s) { return [s.q, 0]; }, span: 0.15 },
    { id: "qy", title: "query y", sym: "\u2202f/\u2202y", at: function (s) { return [s.q, 1]; }, span: 0.15, flip: true }
  ];

  function mount(root) {
    var st, drag = null, pending = false;
    function reset() {
      st = Object.assign(D.particles(), { q: [0.52, 0.565], K: 8, structure: "isotropic", kernel: "wendland_c4", output: "interpolate", sel: 12 });
      center();
    }
    /* sliders of positions span a window around the last dragged place */
    function center() {
      KNOBS.forEach(function (k) {
        var ref = k.at(st, st.sel), v = ref[0][ref[1]];
        k.now = k.range || [Math.max(0, v - k.span), Math.min(1, v + k.span)];
      });
    }

    // ---- controls ----
    var structure = D.segments("structure", [["isotropic", "isotropic"], ["covariant", "covariant"]], function (v) { st.structure = v; update(); });
    var kernel = D.segments("kernel", [["wendland_c4", "Wendland C4"], ["cubic_spline", "Cubic Spline"]], function (v) { st.kernel = v; update(); });
    var K = D.slider("num_neighbors", 4, 16, 1, function (v) { st.K = v; update(); });
    root.appendChild(el("div", { "class": "smd-controls" }, [structure.node, kernel.node, K.node,
      el("button", { type: "button", "class": "smd-chip", text: "Reset", onclick: function () { reset(); update(); } })]));

    // ---- stage ----
    var svg = el("svg:svg", { viewBox: "0 0 400 400", "class": "smd-svg", role: "img", "aria-label": "Particles, the selected particle with its kernel, and the query point" });
    var big = el("div", { "class": "sdf-big" });
    root.appendChild(el("div", { "class": "sdf-body" }, [
      el("div", { "class": "sdf-stage" }, [svg]),
      el("div", { "class": "sdf-side" }, [
        el("div", {}, [el("span", { "class": "smd-label", text: "interpolated value f at the query point" }), big]),
        el("p", { "class": "smd-help" }, [el("b", { text: "Click" }), " a particle to select it, ", el("b", { text: "drag" }),
          " particles or the query point (cross). Then turn the knobs below."]),
        el("p", { "class": "smd-help", text: "Particles are coloured by their field value, dark to light. The ellipse is the kernel of the selected particle." }),
        el("div", { "class": "sdf-key" }, [
          el("span", {}, [key("sdf-curve"), "recomputed value"]),
          el("span", {}, [key("sdf-tangent"), "slope from the gradient"])])])]));
    function key(cls) {
      return el("svg:svg", { viewBox: "0 0 26 10", "aria-hidden": "true" }, [el("svg:line", { x1: 0, x2: 26, y1: 5, y2: 5, "class": cls })]);
    }

    // ---- panels ----
    var grid = el("div", { "class": "sdf-knobs" });
    var panels = KNOBS.map(function (k) {
      var p = { k: k, value: el("output"), slope: el("div", { "class": "sdf-slope" }),
        plot: el("svg:svg", { viewBox: "0 0 " + W + " " + H, "aria-hidden": "true" }) };
      p.input = el("input", { type: "range", min: 0, max: 1, step: 0.002, "aria-label": k.title, oninput: function () { set(k, +p.input.value); } });
      grid.appendChild(el("div", { "class": "sdf-knob" }, [
        el("div", { "class": "sdf-knob-head" }, [el("span", { text: k.title }), p.value]), p.plot, p.input, p.slope]));
      return p;
    });
    var idle = el("p", { "class": "smd-note", text: "The selected particle does not affect the query point: all its gradients are zero. Select one closer to the cross." });
    var code = D.codePanel("all of these in one backward pass");
    root.appendChild(el("div", { "class": "sdf-bottom" }, [
      el("div", { "class": "sdf-group", text: "Inputs: the selected particle j and the query point" }), idle, grid,
      code.node]));

    function set(k, t) { // t in [0, 1], left to right
      var ref = k.at(st, st.sel);
      ref[0][ref[1]] = k.flip ? k.now[1] - t * (k.now[1] - k.now[0]) : k.now[0] + t * (k.now[1] - k.now[0]);
      update();
    }

    // ---- interaction on the stage ----
    svg.addEventListener("pointerdown", function (e) {
      var q = D.pointer(svg, e);
      if (Math.hypot(q[0] - st.q[0], q[1] - st.q[1]) < 0.03) drag = st.q;
      else {
        var i = D.hit(st.pts, q, 0.04);
        if (i < 0) return;
        st.sel = i; drag = st.pts[i];
      }
      svg.setPointerCapture(e.pointerId);
      center(); update();
    });
    svg.addEventListener("pointermove", function (e) {
      if (!drag) return;
      var q = D.pointer(svg, e);
      drag[0] = q[0]; drag[1] = q[1];
      center(); update();
    });
    ["pointerup", "pointercancel"].forEach(function (n) { svg.addEventListener(n, function () { drag = null; }); });

    // ---- render ----
    function update() {
      if (pending) return;
      pending = true;
      requestAnimationFrame(function () { pending = false; draw(); });
    }

    function draw() {
      var g = D.evaluate(st, true), j = st.sel;
      var slopes = { x: g.positions[j][0], y: g.positions[j][1], m: g.weights[j], f: g.fields[j], s: g.size[j], qx: g.query[0], qy: g.query[1] };
      structure.show(st.structure); kernel.show(st.kernel); K.show(st.K);
      idle.hidden = [slopes.x, slopes.y, slopes.m, slopes.f, slopes.s].some(function (v) { return Math.abs(v) > 1e-4; });
      big.textContent = g.value.toFixed(3);
      stage(g);

      // curves; one common scale, so that slopes and heights compare
      var lo = g.value, hi = g.value;
      panels.forEach(function (p) {
        var ref = p.k.at(st, j), keep = ref[0][ref[1]], a = p.k.now[0], b = p.k.now[1];
        p.curve = [];
        for (var i = 0; i <= SAMPLES; i++) {
          ref[0][ref[1]] = a + (b - a) * i / SAMPLES;
          var v = D.evaluate(st).value;
          p.curve.push(v); lo = Math.min(lo, v); hi = Math.max(hi, v);
        }
        ref[0][ref[1]] = keep; p.at = keep;
      });
      var mid = (lo + hi) / 2, half = Math.max((hi - lo) / 2, 0.02) * 1.08;
      function Y(v) { return H / 2 - (v - mid) / half * (H / 2 - PAD); }

      panels.forEach(function (p) {
        var k = p.k, a = k.now[0], b = k.now[1], slope = slopes[k.id];
        function X(v) { var t = (v - a) / (b - a); return PAD + (k.flip ? 1 - t : t) * (W - 2 * PAD); }
        var path = "";
        p.curve.forEach(function (v, i) {
          path += (i ? "L" : "M") + X(a + (b - a) * i / SAMPLES).toFixed(1) + "," + Y(v).toFixed(1);
        });
        D.clear(p.plot);
        var x0 = X(p.at), y0 = Y(g.value), dir = k.flip ? -1 : 1;
        // tangent, 45 units of the plot to each side, cut at its frame
        var dy = slope * (b - a) / (W - 2 * PAD) * dir / half * (H / 2 - PAD), L = 45 / Math.sqrt(1 + dy * dy);
        [el("svg:line", { x1: PAD, x2: W - PAD, y1: H - 1, y2: H - 1, "class": "sdf-axis" }),
          el("svg:path", { d: path, "class": "sdf-curve" }),
          el("svg:line", { x1: x0 - L, y1: y0 + dy * L, x2: x0 + L, y2: y0 - dy * L, "class": "sdf-tangent" }),
          el("svg:circle", { cx: x0, cy: y0, r: 5, "class": "sdf-now" })].forEach(function (n) { p.plot.appendChild(n); });
        var t = (p.at - a) / (b - a);
        p.input.value = k.flip ? 1 - t : t;
        p.value.textContent = (k.flip ? 1 - p.at : p.at).toFixed(2);
        D.clear(p.slope);
        p.slope.appendChild(document.createTextNode(k.sym + " = "));
        p.slope.appendChild(el("b", { text: D.signed(dir * slope) }));
      });

      code.show([
        "value, pullback = smudgy.diff.interpolate(",
        "    pc, field, query_positions, structure=\"" + st.structure + "\",",
        ")",
        "gradients = pullback(np.ones_like(value))",
        "gradients[\"positions\"], gradients[\"weights\"], gradients[\"fields\"]",
        "gradients[\"query_positions\"]",
        "# freeze_smoothing=True adds \"" + (st.structure === "isotropic" ? "smoothing_lengths" : "smoothing_tensors") + "\""
      ]);
    }

    function stage(g) {
      D.clear(svg);
      var E = D.ellipse(st, st.sel), P = st.pts[st.sel], cx = P[0] * VIEW, cy = P[1] * VIEW;
      svg.appendChild(el("svg:ellipse", { cx: cx, cy: cy, rx: E.a * VIEW, ry: E.b * VIEW, "class": "sdf-ellipse",
        transform: "rotate(" + E.th * 180 / Math.PI + " " + cx + " " + cy + ")" }));
      st.pts.forEach(function (p, i) {
        var t = Math.min(1, Math.max(0, st.f[i])), r = 5 * Math.sqrt(st.m[i]);
        svg.appendChild(el("svg:circle", { cx: p[0] * VIEW, cy: p[1] * VIEW, r: r, "class": "sdf-dot", style: "fill:" + D.viridis(t) }));
        if (i === st.sel) svg.appendChild(el("svg:circle", { cx: p[0] * VIEW, cy: p[1] * VIEW, r: r + 3.5, "class": "sdf-ring" }));
      });
      var q = [st.q[0] * VIEW, st.q[1] * VIEW], cross = "M" + (q[0] - 9) + "," + q[1] + "h18M" + q[0] + "," + (q[1] - 9) + "v18";
      svg.appendChild(el("svg:path", { d: cross, "class": "sdf-probe-halo" }));
      svg.appendChild(el("svg:path", { d: cross, "class": "sdf-probe" }));
    }

    reset(); update();
  }
  D.mountAll(".smudgy-diff-knobs", mount);
})();
