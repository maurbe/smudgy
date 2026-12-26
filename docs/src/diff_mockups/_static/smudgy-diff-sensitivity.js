/* "Who matters?": the gradient of one result with respect to one input of
 * all particles, drawn on the particles.
 * Mounts into <div class="smudgy-diff-sensitivity"></div>. */
(function () {
  "use strict";
  var D = window.SmudgyDiff, el = D.el, VIEW = 400;
  var OUTPUTS = [["interpolate", "interpolated value"], ["mass", "mass in a cell"], ["mean", "mean field in a cell"]];
  var INPUTS = [["positions", "positions"], ["weights", "weights"], ["fields", "fields"], ["size", "smoothing"], ["query", "query point"]];
  var ALLOWED = { interpolate: ["positions", "weights", "fields", "size", "query"], mass: ["positions", "weights", "size"],
    mean: ["positions", "weights", "fields", "size"] };
  var SENTENCE = {
    positions: "Arrows point where to move a particle to raise the result; colour and length give the strength.",
    weights: "Blue particles raise the result if they get heavier, red ones lower it.",
    fields: "Blue particles raise the result if their field value rises. Grey ones do not reach the probe.",
    size: "The result if the kernel of a particle grows, with everything else fixed: blue raises it, red lowers it.",
    query: "The arrow shows where to move the query point to raise the interpolated value."
  };

  function mount(root) {
    var st = Object.assign(D.particles(), { q: [0.5, 0.52], K: 8, structure: "covariant", kernel: "wendland_c4",
      output: "mass", input: "positions", cell: 0.125, freezeSmoothing: false, hover: -1 });
    var drag = null, pending = false;

    var output = D.segments("result", OUTPUTS, function (v) {
      st.output = v;
      if (ALLOWED[v].indexOf(st.input) < 0) st.input = "positions";
      update();
    });
    var input = D.segments("gradient with respect to", INPUTS, function (v) { st.input = v; update(); });
    var structure = D.segments("structure", [["isotropic", "isotropic"], ["covariant", "covariant"]], function (v) { st.structure = v; update(); });
    var K = D.slider("num_neighbors", 4, 16, 1, function (v) { st.K = v; update(); });
    var freeze = D.checkbox("freeze_smoothing", function (v) { st.freezeSmoothing = v; update(); });
    root.appendChild(el("div", { "class": "smd-controls" }, [output.node, input.node, structure.node, K.node,
      el("div", { "class": "smd-checks" }, [freeze.node])]));

    var svg = el("svg:svg", { viewBox: "0 0 400 400", "class": "smd-svg", role: "img", "aria-label": "Gradient of the result for every particle" });
    var big = el("div", { "class": "sdf-big" }), label = el("span", { "class": "smd-label" }), note = el("p", { "class": "smd-help" });
    var body = el("tbody"), caption = el("caption");
    root.appendChild(el("div", { "class": "sdf-body" }, [
      el("div", { "class": "sdf-stage" }, [svg]),
      el("div", { "class": "sdf-side" }, [
        el("div", {}, [label, big]), note,
        el("div", { "class": "sdf-key" }, [el("span", {}, ["lowers", el("i", { "class": "sdf-ramp" }), "raises"])]),
        el("table", { "class": "sdf-rank" }, [caption, body]),
        el("p", { "class": "smd-help" }, [el("b", { text: "Drag" }), " the probe or any particle; ", el("b", { text: "hover" }), " a particle to see its kernel."])])]));
    var code = D.codePanel("the same gradient in smudgy");
    root.appendChild(el("div", { "class": "sdf-bottom" }, [code.node]));

    svg.addEventListener("pointerdown", function (e) {
      var q = D.pointer(svg, e), i = D.hit(st.pts, q, 0.03);
      drag = i >= 0 ? st.pts[i] : st.q;
      svg.setPointerCapture(e.pointerId);
      drag[0] = q[0]; drag[1] = q[1];
      update();
    });
    svg.addEventListener("pointermove", function (e) {
      var q = D.pointer(svg, e);
      if (drag) { drag[0] = q[0]; drag[1] = q[1]; update(); return; }
      hover(D.hit(st.pts, q, 0.04));
    });
    ["pointerup", "pointercancel"].forEach(function (n) { svg.addEventListener(n, function () { drag = null; }); });
    svg.addEventListener("pointerleave", function () { if (!drag) hover(-1); });
    function hover(i) { if (i !== st.hover) { st.hover = i; update(); } }

    function update() {
      if (pending) return;
      pending = true;
      requestAnimationFrame(function () { pending = false; draw(); });
    }
    function colour(t) { // -1 ... 1
      return "color-mix(in srgb, var(--smudgy-" + (t < 0 ? "down" : "up") + ") " + Math.round(100 * Math.sqrt(Math.abs(t))) + "%, var(--smudgy-zero))";
    }

    function draw() {
      var g = D.evaluate(st, true), vector = st.input === "positions", query = st.input === "query";
      output.show(st.output); input.show(st.input, ALLOWED[st.output]);
      structure.show(st.structure); K.show(st.K); freeze.show(st.freezeSmoothing);
      label.textContent = OUTPUTS.filter(function (o) { return o[0] === st.output; })[0][1] + (st.output === "interpolate" ? "" : ", cell width " + st.cell);
      big.textContent = g.value.toFixed(3);
      note.textContent = SENTENCE[st.input];

      var strength = st.pts.map(function (p, i) {
        return query ? 0 : vector ? Math.hypot(g.positions[i][0], g.positions[i][1]) : g[st.input][i];
      });
      var top = Math.max.apply(null, strength.map(Math.abs).concat(1e-12));

      D.clear(svg);
      if (st.hover >= 0) {
        var E = D.ellipse(st, st.hover), P = st.pts[st.hover], cx = P[0] * VIEW, cy = P[1] * VIEW;
        svg.appendChild(el("svg:ellipse", { cx: cx, cy: cy, rx: E.a * VIEW, ry: E.b * VIEW, "class": "sdf-ellipse",
          transform: "rotate(" + E.th * 180 / Math.PI + " " + cx + " " + cy + ")" }));
      }
      var x = st.q[0] * VIEW, y = st.q[1] * VIEW, w = st.cell * VIEW;
      ["sdf-probe-halo", "sdf-probe"].forEach(function (cls) {
        svg.appendChild(st.output === "interpolate"
          ? el("svg:path", { d: "M" + (x - 9) + "," + y + "h18M" + x + "," + (y - 9) + "v18", "class": cls })
          : el("svg:rect", { x: x - w / 2, y: y - w / 2, width: w, height: w, "class": cls }));
      });
      st.pts.forEach(function (p, i) {
        svg.appendChild(el("svg:circle", { cx: p[0] * VIEW, cy: p[1] * VIEW, r: 5.5, "class": "sdf-dot",
          style: "fill:" + colour(strength[i] / top) }));
        if (i === st.hover) svg.appendChild(el("svg:circle", { cx: p[0] * VIEW, cy: p[1] * VIEW, r: 9, "class": "sdf-ring" }));
      });
      if (vector) st.pts.forEach(function (p, i) {
        var a = D.arrow(p[0] * VIEW, p[1] * VIEW, g.positions[i][0] / top * 40, g.positions[i][1] / top * 40, "sdf-arrow");
        if (a) svg.appendChild(a);
      });
      if (query) {
        var L = Math.hypot(g.query[0], g.query[1]) || 1, a = D.arrow(x, y, g.query[0] / L * 55, g.query[1] / L * 55, "sdf-arrow");
        if (a) svg.appendChild(a);
      }

      D.clear(body);
      if (query) {
        caption.textContent = "Gradient";
        [["x", g.query[0]], ["y", -g.query[1]]].forEach(function (r) {
          body.appendChild(el("tr", {}, [el("td", { text: r[0] }), el("td", { "class": "sdf-num", text: D.signed(r[1]) }), el("td")]));
        });
      } else {
        caption.textContent = "Strongest particles";
        var order = strength.map(function (s, i) { return i; }).sort(function (a, b) { return Math.abs(strength[b]) - Math.abs(strength[a]); }).slice(0, 6);
        order.forEach(function (i) {
          if (Math.abs(strength[i]) < 1e-9) return;
          var row = el("tr", { onpointerenter: function () { hover(i); } }, [el("td", { text: "#" + i }),
            el("td", { "class": "sdf-num", text: vector ? strength[i].toPrecision(3) : D.signed(strength[i]) }),
            el("td", {}, [el("div", { "class": "sdf-bar", style: "width:" + 100 * Math.abs(strength[i]) / top + "%;background:" + (strength[i] < 0 ? "var(--smudgy-down)" : "var(--smudgy-up)") })])]);
          if (i === st.hover) row.setAttribute("data-on", "");
          body.appendChild(row);
        });
      }

      var names = { positions: "positions", weights: "weights", fields: "fields", query: "query_positions",
        size: st.structure === "isotropic" ? "smoothing_lengths" : "smoothing_tensors" };
      var frozen = st.freezeSmoothing || st.input === "size", interp = st.output === "interpolate";
      if (interp) {
        code.show(["value, pullback = smudgy.diff.interpolate(",
          "    pc, field, query_positions, structure=\"" + st.structure + "\"," + (frozen ? " freeze_smoothing=True," : ""), ")",
          "gradient = pullback(np.ones_like(value))[\"" + names[st.input] + "\"]"]
          .concat(st.input === "size" ? ["# shown above: the change of the result if a kernel grows by a factor"] : []));
        return;
      }
      var own = st.input === "size"; // smoothing as an input of its own
      code.show(["import smudgy.diff.torch as st", "",
        "options = dict(gridnums=128, extent=[[0, 1], [0, 1]], kernel_name=\"wendland_c4\",",
        "               structure=\"" + st.structure + "\", " + (own ? "smoothing=smoothing" : "num_neighbors=" + st.K) + (frozen && !own ? ", freeze_smoothing=True)" : ")"),
        "# cells: the part of the grid inside the square",
        "mass = st.deposit(positions, weights, **options)[cells].sum()"]
        .concat(st.output === "mean" ? ["total = st.deposit(positions, weights, field, **options)[0][cells].sum()", "(total / mass).backward()"] : ["mass.backward()"],
          [{ positions: "positions", weights: "weights", fields: "field", size: "smoothing" }[st.input] + ".grad"],
          own ? ["# shown above: the change of the result if a kernel grows by a factor"] : []));
    }
    update();
  }
  D.mountAll(".smudgy-diff-sensitivity", mount);
})();
