/* smudgy live demo: an in-browser preview of PointCloud.deposit() in 2D.
 *
 * Mounts into every <div class="smudgy-demo"></div> on a page. Particles can
 * be added (click), moved (drag) and removed (double-click); structure,
 * kernel, number of neighbours and grid size are set with the controls. The
 * mass map is recomputed on every change and the matching smudgy code is
 * printed below, ready to copy (with the actual particle positions).
 *
 * This mirrors smudgy's maths but is a preview, not smudgy itself:
 *   - h_i is the distance to the num_neighbors-th nearest neighbour, where a
 *     particle counts as its own first neighbour;
 *   - covariant kernels follow the second moments of those neighbours, scaled
 *     to enclose all of them (ratio_max = 100, volume_preserving = False);
 *   - a deposited kernel ends at support * h, see SUPPORT;
 *   - kernels are sampled at a few points per cell and then rescaled to the
 *     mass of the particle, close to smudgy's integration over each cell.
 * The colour scale is relative to the map's maximum.
 */
(function () {
  "use strict";

  var KERNELS = ["tophat", "tsc", "gaussian", "lucy", "cubic_spline", "quintic_spline",
    "wendland_c2", "wendland_c4", "wendland_c6"];
  // Display names, as in the kernel tutorial; the code panel keeps the
  // kernel_name values themselves.
  var KERNEL_LABELS = {
    tophat: "Tophat", tsc: "TSC", gaussian: "Gaussian", lucy: "Lucy",
    cubic_spline: "Cubic Spline", quintic_spline: "Quintic Spline",
    wendland_c2: "Wendland C2", wendland_c4: "Wendland C4", wendland_c6: "Wendland C6"
  };
  var SEPARABLE_KERNELS = ["tophat", "tsc", "gaussian"];
  var STRUCTURES = ["separable", "isotropic", "covariant"];
  var VIRIDIS = [[68, 1, 84], [71, 45, 123], [59, 82, 139], [44, 114, 142], [33, 145, 140],
    [40, 174, 128], [94, 201, 98], [173, 220, 48], [253, 231, 37]];
  var VIEW = 480; // SVG user units across the plot

  // Kernel radius in units of h (smudgy/backend/kernel_table.py)
  var SUPPORT = { tophat: 0.5, tsc: 1.5, gaussian: 3, lucy: 1, cubic_spline: 1, quintic_spline: 3,
    wendland_c2: 2, wendland_c4: 2, wendland_c6: 2 };

  // Profile (any normalisation) at q = distance / kernel radius
  function kernel(name, q) {
    if (q >= 1) return 0;
    var p = Math.pow;
    switch (name) {
      case "tophat": return 1;
      case "tsc": return 1 - q;
      case "gaussian": return Math.exp(-9 * q * q);
      case "lucy": return (1 + 3 * q) * p(1 - q, 3);
      case "cubic_spline": return q < 0.5 ? 1 - 6 * q * q + 6 * q * q * q : 2 * p(1 - q, 3);
      case "quintic_spline": {
        var s = 3 * q;
        return (p(3 - s, 5) - 6 * (s < 2 ? p(2 - s, 5) : 0) + 15 * (s < 1 ? p(1 - s, 5) : 0)) / 66;
      }
      case "wendland_c2": return p(1 - q, 4) * (1 + 4 * q);
      case "wendland_c4": return p(1 - q, 6) * (1 + 6 * q + 35 / 3 * q * q);
      default: return p(1 - q, 8) * (1 + 8 * q + 25 * q * q + 32 * q * q * q); // wendland_c6
    }
  }

  function preset(name) {
    var pts = [], i, t, seed = 7;
    function rnd() { seed = (seed * 16807) % 2147483647; return seed / 2147483647; }
    if (name === "filament") {
      for (i = 0; i < 26; i++) {
        t = i / 25;
        pts.push([0.15 + 0.7 * t + 0.03 * (rnd() - 0.5),
          0.25 + 0.45 * t + 0.12 * Math.sin(t * 5) + 0.04 * (rnd() - 0.5)]);
      }
      for (i = 0; i < 8; i++) pts.push([0.1 + 0.8 * rnd(), 0.1 + 0.8 * rnd()]);
    } else if (name === "clusters") {
      [[0.3, 0.35, 10, 0.07], [0.7, 0.65, 12, 0.05], [0.68, 0.25, 6, 0.09]].forEach(function (c) {
        for (i = 0; i < c[2]; i++) {
          var a = rnd() * 2 * Math.PI, r = c[3] * Math.sqrt(rnd());
          pts.push([c[0] + r * Math.cos(a), c[1] + r * Math.sin(a)]);
        }
      });
      for (i = 0; i < 6; i++) pts.push([0.1 + 0.8 * rnd(), 0.1 + 0.8 * rnd()]);
    } else if (name === "random") {
      for (i = 0; i < 40; i++) pts.push([0.05 + 0.9 * rnd(), 0.05 + 0.9 * rnd()]);
    }
    return pts;
  }

  /* Smoothing length h (and, for covariant, ellipse axes A, B and angle th)
     plus the neighbour list of every particle, itself included. Positions in
     [0, 1]^2. */
  function smoothing(pts, structure, nngb) {
    var N = pts.length, k = Math.min(nngb, N), out = [];
    for (var i = 0; i < N; i++) {
      var d = [];
      for (var j = 0; j < N; j++) {
        var dx = pts[j][0] - pts[i][0], dy = pts[j][1] - pts[i][1];
        d.push({ j: j, dx: dx, dy: dy, r: Math.sqrt(dx * dx + dy * dy) });
      }
      d.sort(function (a, b) { return a.r - b.r || (a.j === i ? -1 : b.j === i ? 1 : 0); });
      var nb = d.slice(0, k);
      var h = k > 1 ? Math.max(nb[k - 1].r, 0.005) : 0.2, A = h, B = h, th = 0;
      if (structure === "covariant" && k >= 2) {
        var sxx = 0, sxy = 0, syy = 0;
        nb.forEach(function (o) { sxx += o.dx * o.dx; sxy += o.dx * o.dy; syy += o.dy * o.dy; });
        sxx /= k; sxy /= k; syy /= k;
        var tr = (sxx + syy) / 2, df = Math.sqrt(Math.max(tr * tr - (sxx * syy - sxy * sxy), 0));
        var l1 = tr + df, l2 = Math.max(tr - df, l1 / 1e4); // ratio_max = 100
        var a = Math.sqrt(l1), b = Math.sqrt(l2), zeta = 0;
        th = 0.5 * Math.atan2(2 * sxy, sxx - syy);
        var c = Math.cos(th), si = Math.sin(th);
        nb.forEach(function (o) {
          zeta = Math.max(zeta, Math.hypot((o.dx * c + o.dy * si) / a, (o.dy * c - o.dx * si) / b));
        });
        if (zeta > 0) { A = Math.max(a * zeta, 0.001); B = Math.max(b * zeta, 0.001); }
      }
      out.push({ h: h, A: A, B: B, th: th, nb: nb.map(function (o) { return o.j; }) });
    }
    return out;
  }

  function deposit(pts, sm, st) {
    var g = st.grid, f = new Float64Array(g * g), sup = SUPPORT[st.kernel], sep = st.structure === "separable";
    pts.forEach(function (p, n) {
      var s = sm[n], A = sup * s.A, B = sup * s.B, c = Math.cos(s.th), si = Math.sin(s.th);
      // half size of the box around the kernel, and samples per cell and axis
      var rx = sep ? A : Math.hypot(A * c, B * si), ry = sep ? A : Math.hypot(A * si, B * c);
      var m = Math.min(12, Math.max(1, Math.ceil(4 / (Math.min(A, B) * g)))), gm = g * m;
      var x0 = Math.floor((p[0] - rx) * gm), x1 = Math.ceil((p[0] + rx) * gm);
      var y0 = Math.floor((p[1] - ry) * gm), y1 = Math.ceil((p[1] + ry) * gm), sum = 0, hits = [];
      for (var y = y0; y <= y1; y++) {
        for (var x = x0; x <= x1; x++) {
          var dx = (x + 0.5) / gm - p[0], dy = (y + 0.5) / gm - p[1], v;
          if (sep) v = kernel(st.kernel, Math.abs(dx) / A) * kernel(st.kernel, Math.abs(dy) / A);
          else v = kernel(st.kernel, Math.hypot((dx * c + dy * si) / A, (dy * c - dx * si) / B));
          if (v === 0) continue;
          var inside = x >= 0 && y >= 0 && x < gm && y < gm;
          // like smudgy, isotropic and covariant kernels keep their mass in the grid
          if (sep || inside) sum += v;
          if (inside) hits.push(Math.floor(y / m) * g + Math.floor(x / m), v);
        }
      }
      // too small to be hit by a sample: all mass in one cell
      if (sum === 0) f[Math.min(g - 1, Math.floor(p[1] * g)) * g + Math.min(g - 1, Math.floor(p[0] * g))] += 1;
      for (var i = 0; i < hits.length; i += 2) f[hits[i]] += hits[i + 1] / sum;
    });
    return f;
  }

  function paint(canvas, f, g, logScale) {
    canvas.width = g; canvas.height = g;
    var ctx = canvas.getContext("2d"), im = ctx.createImageData(g, g), mx = 0, i;
    for (i = 0; i < f.length; i++) if (f[i] > mx) mx = f[i];
    for (i = 0; i < f.length; i++) {
      var t = mx > 0 ? f[i] / mx : 0;
      if (logScale) t = f[i] > 0 ? Math.max(0, 1 + Math.log10(f[i] / mx) / 3) : 0;
      var z = t * 8, k0 = Math.min(7, Math.floor(z)), fr = z - k0, a = VIRIDIS[k0], b = VIRIDIS[k0 + 1];
      im.data[i * 4] = a[0] + (b[0] - a[0]) * fr;
      im.data[i * 4 + 1] = a[1] + (b[1] - a[1]) * fr;
      im.data[i * 4 + 2] = a[2] + (b[2] - a[2]) * fr;
      im.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(im, 0, 0);
  }

  function el(tag, attrs, children) {
    var e = tag.indexOf("svg:") === 0
      ? document.createElementNS("http://www.w3.org/2000/svg", tag.slice(4))
      : document.createElement(tag);
    Object.keys(attrs || {}).forEach(function (k) {
      if (k === "text") e.textContent = attrs[k];
      else if (k.indexOf("on") === 0) e.addEventListener(k.slice(2), attrs[k]);
      else e.setAttribute(k, attrs[k]);
    });
    (children || []).forEach(function (c) { if (c) e.appendChild(c); });
    return e;
  }

  /* Pygments-style token spans so the site's code colours apply. */
  function highlight(line) {
    var re = /(#.*$)|("[^"]*")|(\b(?:import|as|None|True|False)\b)|(\b\d[\d_.]*\b)/g, out = [], last = 0, m;
    var frag = document.createDocumentFragment();
    while ((m = re.exec(line))) {
      if (m.index > last) frag.appendChild(document.createTextNode(line.slice(last, m.index)));
      var cls = m[1] ? "c1" : m[2] ? "s2" : m[3] ? "k" : "mi";
      frag.appendChild(el("span", { "class": cls, text: m[0] }));
      last = re.lastIndex;
    }
    if (last < line.length) frag.appendChild(document.createTextNode(line.slice(last)));
    return frag;
  }

  function mount(root) {
    var st = {
      pts: preset("filament"), structure: "covariant", kernel: "cubic_spline",
      nngb: 8, grid: 48, showKernels: true, logScale: false, drag: -1, hover: -1
    };
    var sm = [];
    var uid = "smd" + Math.random().toString(36).slice(2, 8);

    // ---- controls -------------------------------------------------------
    var structBtns = STRUCTURES.map(function (s) {
      return el("button", { type: "button", role: "radio", "class": "smd-seg", "data-v": s, text: s,
        onclick: function () { st.structure = s; update(); } });
    });
    var kernelSel = el("select", { id: uid + "-k", onchange: function () { st.kernel = kernelSel.value; update(); } },
      KERNELS.map(function (k) { return el("option", { value: k, text: KERNEL_LABELS[k] }); }));
    var nngbIn = el("input", { type: "range", min: "2", max: "24", step: "1", id: uid + "-n",
      oninput: function () { st.nngb = +nngbIn.value; update(); } });
    var gridIn = el("input", { type: "range", min: "16", max: "96", step: "8", id: uid + "-g",
      oninput: function () { st.grid = +gridIn.value; update(); } });
    var nngbOut = el("output", { "for": uid + "-n" }), gridOut = el("output", { "for": uid + "-g" });
    var showK = el("input", { type: "checkbox", id: uid + "-s", checked: "checked",
      onchange: function () { st.showKernels = showK.checked; draw(); } });
    var logIn = el("input", { type: "checkbox", id: uid + "-l",
      onchange: function () { st.logScale = logIn.checked; update(); } });

    var presets = el("div", { "class": "smd-field smd-presets" }, [
      el("span", { "class": "smd-label", text: "dataset" }),
      el("div", { "class": "smd-chips" },
        [["Filament", "filament"], ["Clusters", "clusters"], ["Random", "random"], ["Clear", "clear"]].map(function (p) {
          return el("button", { type: "button", "class": "smd-chip", text: p[0],
            onclick: function () { st.pts = p[1] === "clear" ? [] : preset(p[1]); st.hover = -1; update(); } });
        }))]);

    var controls = el("div", { "class": "smd-controls" }, [
      el("div", { "class": "smd-field" }, [
        el("span", { "class": "smd-label", id: uid + "-sl", text: "structure" }),
        el("div", { "class": "smd-segs", role: "radiogroup", "aria-labelledby": uid + "-sl" }, structBtns)]),
      el("label", { "class": "smd-field", "for": uid + "-k" }, [el("span", { "class": "smd-label", text: "kernel" }), kernelSel]),
      el("label", { "class": "smd-field smd-range", "for": uid + "-n" }, [
        el("span", { "class": "smd-label" }, [document.createTextNode("num_neighbors "), nngbOut]), nngbIn]),
      el("label", { "class": "smd-field smd-range", "for": uid + "-g" }, [
        el("span", { "class": "smd-label" }, [document.createTextNode("gridnums "), gridOut]), gridIn]),
      // second row: dataset presets on the left, display toggles on the right
      el("div", { "class": "smd-row2" }, [
        presets,
        el("div", { "class": "smd-checks" }, [
          el("label", { "for": uid + "-s" }, [showK, document.createTextNode(" kernels")]),
          el("label", { "for": uid + "-l" }, [logIn, document.createTextNode(" log scale")])])])
    ]);

    // ---- plot -----------------------------------------------------------
    var canvas = el("canvas", { "class": "smd-field-img", "aria-hidden": "true" });
    var svg = el("svg:svg", { viewBox: "0 0 " + VIEW + " " + VIEW, "class": "smd-svg", role: "img" });
    var gShapes = el("svg:g"), gLinks = el("svg:g"), gDots = el("svg:g");
    svg.appendChild(gShapes); svg.appendChild(gLinks); svg.appendChild(gDots);
    var veil = el("div", { "class": "smd-veil", hidden: "hidden" });
    var cbMin = el("span", { text: "0" });
    var plot = el("div", { "class": "smd-plot" }, [
      el("div", { "class": "smd-stage" }, [canvas, svg, veil]),
      el("div", { "class": "smd-cbar", "aria-hidden": "true" }, [el("span", { text: "max" }), el("div", { "class": "smd-cbar-ramp" }), cbMin])
    ]);

    // ---- side panel -----------------------------------------------------
    var nbHint = el("span", {});
    var help = el("p", { "class": "smd-help" }, [
      el("b", { text: "Click" }), document.createTextNode(" to add a particle, "),
      el("b", { text: "drag" }), document.createTextNode(" to move it, "),
      el("b", { text: "double-click" }), document.createTextNode(" to remove it. Hover a particle to see its "),
      nbHint, document.createTextNode(" neighbours (itself included); its kernel is outlined.")]);
    var statN = el("b"), statH = el("b"), statHL = el("span"), statG = el("b");
    var stats = el("div", { "class": "smd-stats" }, [
      el("div", {}, [el("span", { text: "particles" }), statN]),
      el("div", {}, [statHL, statH]),
      el("div", {}, [el("span", { text: "grid" }), statG])]);
    var caution = el("div", { "class": "admonition danger", hidden: "hidden" }, [
      el("p", { "class": "admonition-title", text: "Caution" }),
      el("p", { text: "The separable structure only supports the Tophat, TSC and Gaussian kernels; smudgy raises an error here." })]);
    var fewNote = el("p", { "class": "smd-note", hidden: "hidden" });
    var pre = el("pre"), copyBtn = el("button", { type: "button", "class": "smd-copy", text: "Copy" });
    var code = el("div", { "class": "smd-code" }, [
      el("div", { "class": "smd-code-head" }, [el("span", { text: "the same thing in smudgy" }), copyBtn]),
      // <section>, not <div>: sphinx-copybutton targets "div.highlight pre" and would add a
      // second button that copies the shortened code; the Pygments colours still apply.
      el("section", { "class": "highlight smd-hl notranslate" }, [pre])]);
    var foot = el("p", { "class": "smd-foot", text: "In-browser preview: kernels are sampled at a few points per cell. " +
      "smudgy integrates them over each cell (integration_method), so small kernels deposit more accurately." });
    var side = el("div", { "class": "smd-side" }, [help, stats, caution, fewNote]);

    root.appendChild(controls);
    root.appendChild(el("div", { "class": "smd-body" }, [plot, side]));
    root.appendChild(el("div", { "class": "smd-bottom" }, [code, foot]));

    // ---- interaction ----------------------------------------------------
    function at(e) {
      var r = svg.getBoundingClientRect();
      return [Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), Math.min(1, Math.max(0, (e.clientY - r.top) / r.height))];
    }
    function nearest(q) {
      var best = -1, bd = 14 / VIEW;
      st.pts.forEach(function (p, i) { var d = Math.hypot(p[0] - q[0], p[1] - q[1]); if (d < bd) { bd = d; best = i; } });
      return best;
    }
    svg.addEventListener("pointerdown", function (e) {
      if (e.button !== 0) return;
      var q = at(e), i = nearest(q);
      try { svg.setPointerCapture(e.pointerId); } catch (x) { /* ignore */ }
      if (i >= 0) { st.drag = i; } else { st.pts.push(q); st.drag = st.pts.length - 1; update(); }
      e.preventDefault();
    });
    svg.addEventListener("pointermove", function (e) {
      var q = at(e);
      if (st.drag >= 0) { st.pts[st.drag] = q; st.hover = st.drag; update(); }
      else { var i = nearest(q); if (i !== st.hover) { st.hover = i; draw(); } }
    });
    svg.addEventListener("pointerup", function () { st.drag = -1; });
    svg.addEventListener("pointerleave", function () { if (st.drag < 0 && st.hover >= 0) { st.hover = -1; draw(); } });
    svg.addEventListener("dblclick", function (e) {
      var i = nearest(at(e));
      if (i >= 0) { st.pts.splice(i, 1); st.hover = -1; st.drag = -1; update(); }
    });

    var codeText = "";
    copyBtn.addEventListener("click", function () {
      var done = function () {
        copyBtn.textContent = "Copied, points included";
        setTimeout(function () { copyBtn.textContent = "Copy"; }, 2000);
      };
      if (navigator.clipboard) navigator.clipboard.writeText(codeText).then(done, function () {});
    });

    // ---- render ---------------------------------------------------------
    function update() {
      var invalid = st.structure === "separable" && SEPARABLE_KERNELS.indexOf(st.kernel) < 0;
      sm = smoothing(st.pts, st.structure, st.nngb);
      paint(canvas, invalid ? new Float64Array(st.grid * st.grid) : deposit(st.pts, sm, st), st.grid, st.logScale);
      veil.hidden = !invalid; caution.hidden = !invalid;

      structBtns.forEach(function (b) { b.setAttribute("aria-checked", String(b.getAttribute("data-v") === st.structure)); });
      kernelSel.value = st.kernel; nngbIn.value = st.nngb; gridIn.value = st.grid;
      nngbOut.textContent = st.nngb; gridOut.textContent = st.grid; nbHint.textContent = st.nngb;
      cbMin.textContent = st.logScale ? "1e-3" : "0";

      var N = st.pts.length, k = Math.min(st.nngb, N);
      var hm = 0; sm.forEach(function (s) { hm += Math.sqrt(s.A * s.B); });
      statN.textContent = N; statG.textContent = st.grid + "×" + st.grid;
      statHL.textContent = st.structure === "covariant" ? "mean √(ab)" : "mean h";
      statH.textContent = N ? (hm / N).toFixed(3) : "–";
      fewNote.hidden = !(N > 0 && k < st.nngb);
      fewNote.textContent = "Only " + N + " particles: using " + k + " neighbours instead of " + st.nngb + ".";
      svg.setAttribute("aria-label", "Deposited mass map of " + N + " particles with " + st.structure + " " + KERNEL_LABELS[st.kernel] + " kernels");

      var lines = [
        "import numpy as np",
        "import smudgy as sm",
        "",
        "positions = np.array([...])  # the " + N + " points above",
        "pc = sm.PointCloud(positions=positions)",
        "pc.global_setup(structure=\"" + st.structure + "\",",
        "                kernel_name=\"" + st.kernel + "\", num_neighbors=" + st.nngb + ")",
        "pc.compute_smoothing()",
        "mass = pc.deposit(None, averaged=False, gridnums=" + st.grid + ",",
        "                  extent=[[0, 1], [0, 1]])"
      ];
      pre.textContent = "";
      lines.forEach(function (l, i) { pre.appendChild(highlight(l)); if (i < lines.length - 1) pre.appendChild(document.createTextNode("\n")); });
      var full = lines.slice();
      // y grows downwards on screen: flip it so the deposited map matches the picture
      full[3] = "positions = np.array([" + st.pts.map(function (p) {
        return "[" + p[0].toFixed(3) + ", " + (1 - p[1]).toFixed(3) + "]";
      }).join(", ") + "])";
      codeText = full.join("\n") + "\n";
      draw();
    }

    function draw() {
      [gShapes, gLinks, gDots].forEach(function (g) { while (g.firstChild) g.removeChild(g.firstChild); });
      var P = st.pts, sup = SUPPORT[st.kernel], nb = st.hover >= 0 && sm[st.hover] ? sm[st.hover].nb : [];
      svg.style.cursor = st.drag >= 0 ? "grabbing" : st.hover >= 0 ? "grab" : "crosshair";
      if (st.showKernels) {
        P.forEach(function (p, i) {
          var s = sm[i], cx = p[0] * VIEW, cy = p[1] * VIEW, act = i === st.hover, shape;
          if (st.structure === "separable") {
            var w = 2 * sup * s.h * VIEW;
            shape = el("svg:rect", { x: cx - w / 2, y: cy - w / 2, width: w, height: w, rx: 2 });
          } else if (st.structure === "isotropic") {
            shape = el("svg:circle", { cx: cx, cy: cy, r: sup * s.h * VIEW });
          } else {
            shape = el("svg:ellipse", { cx: cx, cy: cy, rx: sup * s.A * VIEW, ry: sup * s.B * VIEW,
              transform: "rotate(" + (s.th * 180 / Math.PI).toFixed(1) + " " + cx + " " + cy + ")" });
          }
          shape.setAttribute("class", act ? "smd-kernel smd-active" : "smd-kernel");
          gShapes.appendChild(shape);
        });
      }
      nb.forEach(function (j) {
        gLinks.appendChild(el("svg:line", { x1: P[st.hover][0] * VIEW, y1: P[st.hover][1] * VIEW,
          x2: P[j][0] * VIEW, y2: P[j][1] * VIEW, "class": "smd-link" }));
      });
      P.forEach(function (p, i) {
        var cls = i === st.hover ? "smd-dot smd-active" : nb.indexOf(i) >= 0 ? "smd-dot smd-nb" : "smd-dot";
        gDots.appendChild(el("svg:circle", { cx: p[0] * VIEW, cy: p[1] * VIEW, r: i === st.hover ? 7 : 5, "class": cls }));
      });
    }

    update();
  }

  function init() {
    document.querySelectorAll(".smudgy-demo:not([data-mounted])").forEach(function (root) {
      root.setAttribute("data-mounted", "");
      mount(root);
    });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
