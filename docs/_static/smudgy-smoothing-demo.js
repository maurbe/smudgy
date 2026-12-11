/* smudgy smoothing demo: how smudgy builds the smoothing kernel of one
 * particle, step by step, in 2D.
 *
 * Mounts into every <div class="smudgy-smoothing-demo"></div> on a page.
 * Grey particles (a filament plus a few strays) can be dragged; clicking a
 * particle selects it (red). A stepper walks through the construction of its
 * kernel:
 *   1. the K nearest neighbours (self included) and h = distance to the K-th;
 *      isotropic support |x - x_i| / h <= 1 (Euclidean distance);
 *   2. the second-moment tensor Sigma of the neighbours about x_i, drawn as
 *      its 1-sigma ellipse, sigma_1,2 = sqrt(eigenvalues of Sigma);
 *   3. the clamp sigma_2 >= sigma_1 / ratio_max;
 *   4. the scaling by zeta_max, the largest Mahalanobis distance of any
 *      neighbour, so the ellipse H = zeta_max Sigma^1/2 passes through the
 *      farthest one; covariant support |H^-1 (x - x_i)| <= 1;
 *   5. volume_preserving=True: rescale the axes so that a * b = h^2.
 * Inside the support, pixels are coloured by the normalised distance q
 * (Purples, dark at the particle).
 *
 * The maths follows smudgy's NumPy backend (backend/numpy/smoothing.py) for
 * equal particle weights.
 */
(function () {
  "use strict";

  // matplotlib's Purples colour map, sampled at nine points (light to dark).
  var PURPLES = [[252, 251, 253], [239, 237, 245], [218, 218, 235], [188, 189, 220], [158, 154, 200],
    [128, 125, 186], [106, 81, 163], [84, 39, 143], [63, 0, 125]];
  var STEPS = [
    { title: "1 \u00B7 neighbours and h", short: "neighbours" },
    { title: "2 \u00B7 second moment \u03A3", short: "\u03A3" },
    { title: "3 \u00B7 clamp with ratio_max", short: "clamp" },
    { title: "4 \u00B7 scale to the farthest neighbour", short: "\u03B6_max" },
    { title: "5 \u00B7 volume preserving", short: "volume" }
  ];
  var RATIOS = [1, 1.5, 2, 3, 5, 10, 100];
  var VIEW = 400; // SVG user units across the stage
  var RES = 320; // canvas pixels across the stage
  var SELECTED = 6; // initially selected particle of the preset

  function purples(t) { // t = 0 light, 1 dark
    var z = Math.min(1, Math.max(0, t)) * (PURPLES.length - 1);
    var k = Math.min(PURPLES.length - 2, Math.floor(z)), f = z - k, a = PURPLES[k], b = PURPLES[k + 1];
    return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
  }

  // Same filament as the Quick start demo, plus a few stray particles.
  function preset() {
    var pts = [], i, t, seed = 7;
    function rnd() { seed = (seed * 16807) % 2147483647; return seed / 2147483647; }
    for (i = 0; i < 26; i++) {
      t = i / 25;
      pts.push([0.15 + 0.7 * t + 0.03 * (rnd() - 0.5),
        0.25 + 0.45 * t + 0.12 * Math.sin(t * 5) + 0.04 * (rnd() - 0.5)]);
    }
    for (i = 0; i < 8; i++) pts.push([0.1 + 0.8 * rnd(), 0.1 + 0.8 * rnd()]);
    return pts;
  }

  /* Every intermediate quantity of the smoothing of particle i. */
  function smoothing(pts, i, K, ratioMax) {
    var d = pts.map(function (p, j) {
      var dx = p[0] - pts[i][0], dy = p[1] - pts[i][1];
      return { j: j, dx: dx, dy: dy, r: Math.sqrt(dx * dx + dy * dy) };
    });
    d.sort(function (u, v) { return u.r - v.r || (u.j === i ? -1 : v.j === i ? 1 : 0); });
    var nb = d.slice(0, Math.min(K, d.length)), h = nb[nb.length - 1].r;

    var sxx = 0, sxy = 0, syy = 0;
    nb.forEach(function (o) { sxx += o.dx * o.dx; sxy += o.dx * o.dy; syy += o.dy * o.dy; });
    sxx /= nb.length; sxy /= nb.length; syy /= nb.length;
    var tr = (sxx + syy) / 2, df = Math.sqrt(Math.max(tr * tr - (sxx * syy - sxy * sxy), 0));
    var th = 0.5 * Math.atan2(2 * sxy, sxx - syy), c = Math.cos(th), s = Math.sin(th);
    var s1 = Math.sqrt(tr + df), s2raw = Math.sqrt(Math.max(tr - df, 0));
    var s2 = Math.max(s2raw, s1 / ratioMax);
    var zeta = 0, far = i;
    nb.forEach(function (o) {
      var u = (o.dx * c + o.dy * s) / s1, w = (-o.dx * s + o.dy * c) / s2, z = u * u + w * w;
      if (z > zeta) { zeta = z; far = o.j; }
    });
    zeta = Math.sqrt(zeta);
    var a = zeta * s1, b = zeta * s2, f = h / Math.sqrt(a * b);
    return { h: h, sxx: sxx, sxy: sxy, syy: syy, th: th, s1: s1, s2raw: s2raw, s2: s2,
      clamped: s2 > s2raw, zeta: zeta, far: far, a: a, b: b, va: a * f, vb: b * f,
      nb: nb.map(function (o) { return o.j; }) };
  }

  // Normalised distance of the offset (dx, dy) for an ellipse (a, b, th).
  function qEllipse(a, b, th, dx, dy) {
    var c = Math.cos(th), s = Math.sin(th), u = dx * c + dy * s, w = -dx * s + dy * c;
    return Math.sqrt(u * u / (a * a) + w * w / (b * b));
  }

  function el(tag, attrs, children) {
    var e = tag.indexOf("svg:") === 0
      ? document.createElementNS("http://www.w3.org/2000/svg", tag.slice(4))
      : document.createElement(tag);
    Object.keys(attrs || {}).forEach(function (k) {
      if (k === "text") e.textContent = attrs[k];
      else if (k === "html") e.innerHTML = attrs[k];
      else if (k.indexOf("on") === 0) e.addEventListener(k.slice(2), attrs[k]);
      else e.setAttribute(k, attrs[k]);
    });
    (children || []).forEach(function (c) { if (c) e.appendChild(c); });
    return e;
  }

  function fmt(x) { return x.toFixed(3); }

  function mount(root) {
    var st = { pts: preset(), sel: SELECTED, K: 8, ratio: 6, step: 0, drag: -1, moved: false };
    var sm;
    var uid = "sms" + Math.random().toString(36).slice(2, 8);

    // ---- controls -------------------------------------------------------
    var prev = el("button", { type: "button", "class": "smd-chip", text: "\u2190 Prev",
      onclick: function () { go(st.step - 1); } });
    var next = el("button", { type: "button", "class": "smd-chip", text: "Next \u2192",
      onclick: function () { go(st.step + 1); } });
    var chips = STEPS.map(function (S, k) {
      return el("button", { type: "button", "class": "smd-seg", "aria-pressed": "false",
        title: S.title, text: String(k + 1), onclick: function () { go(k); } });
    });
    var kIn = el("input", { type: "range", min: "3", max: "16", step: "1", id: uid + "-k",
      oninput: function () { st.K = +kIn.value; update(); } });
    var kOut = el("output", { "for": uid + "-k" });
    var rIn = el("input", { type: "range", min: "0", max: String(RATIOS.length - 1), step: "1", id: uid + "-r",
      oninput: function () { st.ratio = +rIn.value; update(); } });
    var rOut = el("output", { "for": uid + "-r" });
    var reset = el("button", { type: "button", "class": "smd-chip", text: "Reset",
      onclick: function () { st.pts = preset(); st.sel = SELECTED; update(); } });
    root.appendChild(el("div", { "class": "smd-controls" }, [
      el("div", { "class": "smd-field" }, [
        el("span", { "class": "smd-label", text: "step" }),
        el("div", { "class": "sms-stepper" }, [prev, el("div", { "class": "smd-segs" }, chips), next])]),
      el("label", { "class": "smd-field smd-range", "for": uid + "-k" }, [
        el("span", { "class": "smd-label" }, [document.createTextNode("num_neighbors "), kOut]), kIn]),
      el("label", { "class": "smd-field smd-range", "for": uid + "-r" }, [
        el("span", { "class": "smd-label" }, [document.createTextNode("ratio_max "), rOut]), rIn]),
      reset
    ]));

    // ---- stage + side card ----------------------------------------------
    var canvas = el("canvas", { "class": "sms-img", width: RES, height: RES, "aria-hidden": "true" });
    var svg = el("svg:svg", { viewBox: "0 0 " + VIEW + " " + VIEW, "class": "smd-svg", role: "img",
      "aria-label": "Smoothing kernel of the selected particle" });
    var gFill = el("svg:g"), gLines = el("svg:g"), gShapes = el("svg:g"), gDots = el("svg:g");
    [gFill, gLines, gShapes, gDots].forEach(function (g) { svg.appendChild(g); });
    var cbar = el("div", { "class": "sms-cbar", "aria-hidden": "true" }, [
      el("span", { text: "q = 1" }), el("div", { "class": "sms-cbar-ramp" }), el("span", { text: "0" })]);
    var cardTitle = el("div", { "class": "sms-card-title" });
    var cardText = el("p", { "class": "sms-card-text" });
    var cardMath = el("div", { "class": "sms-card-math" });
    var cardNums = el("div", { "class": "smd-stats sms-nums" });
    root.appendChild(el("div", { "class": "sms-body" }, [
      el("div", { "class": "sms-stage" }, [canvas, svg]), cbar,
      el("div", { "class": "sms-card" }, [cardTitle, cardText, cardMath, cardNums])]));
    root.appendChild(el("p", { "class": "smd-help sms-help" }, [
      el("b", { text: "Click" }), document.createTextNode(" a particle to select it, "),
      el("b", { text: "drag" }), document.createTextNode(" particles to change its neighbourhood, and step through how its kernel is built. The colour is the normalised distance "),
      el("i", { text: "q" }), document.createTextNode(" to the selected particle; the kernel ends at "),
      el("i", { text: "q" }), document.createTextNode(" = 1.")]));

    // ---- interaction ----------------------------------------------------
    function at(e) {
      var r = svg.getBoundingClientRect();
      return [Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), Math.min(1, Math.max(0, (e.clientY - r.top) / r.height))];
    }
    function nearest(q) {
      var best = -1, bd = 16 / VIEW;
      st.pts.forEach(function (p, i) { var d = Math.hypot(p[0] - q[0], p[1] - q[1]); if (d < bd) { bd = d; best = i; } });
      return best;
    }
    svg.addEventListener("pointerdown", function (e) {
      if (e.button !== 0) return;
      var i = nearest(at(e));
      if (i < 0) return;
      try { svg.setPointerCapture(e.pointerId); } catch (x) { /* ignore */ }
      st.drag = i; st.moved = false;
      e.preventDefault();
    });
    svg.addEventListener("pointermove", function (e) {
      if (st.drag >= 0) { st.pts[st.drag] = at(e); st.moved = true; update(); }
      else svg.style.cursor = nearest(at(e)) >= 0 ? "grab" : "default";
    });
    svg.addEventListener("pointerup", function () {
      if (st.drag >= 0 && !st.moved) { st.sel = st.drag; update(); }
      st.drag = -1;
    });

    function go(k) { st.step = Math.max(0, Math.min(STEPS.length - 1, k)); update(); }

    // ---- render ---------------------------------------------------------
    function update() {
      sm = smoothing(st.pts, st.sel, st.K, RATIOS[st.ratio]);
      kIn.value = st.K; kOut.textContent = st.K;
      rIn.value = st.ratio; rOut.textContent = RATIOS[st.ratio];
      prev.disabled = st.step === 0; next.disabled = st.step === STEPS.length - 1;
      chips.forEach(function (c, k) { c.setAttribute("aria-pressed", k === st.step ? "true" : "false"); });
      paint();
      draw();
      card();
    }

    // q of the kernel shown in the current step, or null for no fill
    function qFn() {
      var s = sm;
      if (st.step === 0) return function (dx, dy) { return Math.sqrt(dx * dx + dy * dy) / s.h; };
      if (st.step === 3) return function (dx, dy) { return qEllipse(s.a, s.b, s.th, dx, dy); };
      if (st.step === 4) return function (dx, dy) { return qEllipse(s.va, s.vb, s.th, dx, dy); };
      return null;
    }

    function paint() {
      var ctx = canvas.getContext("2d"), im = ctx.createImageData(RES, RES), q = qFn(), P = st.pts[st.sel];
      if (q) {
        for (var y = 0; y < RES; y++) {
          for (var x = 0; x < RES; x++) {
            var v = q((x + 0.5) / RES - P[0], (y + 0.5) / RES - P[1]);
            if (v < 1) {
              var c = purples(1 - v), o = 4 * (y * RES + x);
              im.data[o] = c[0]; im.data[o + 1] = c[1]; im.data[o + 2] = c[2]; im.data[o + 3] = 235;
            }
          }
        }
      }
      ctx.putImageData(im, 0, 0);
      cbar.style.visibility = q ? "visible" : "hidden";
    }

    function ellipse(a, b, cls) {
      var P = st.pts[st.sel];
      return el("svg:ellipse", { cx: P[0] * VIEW, cy: P[1] * VIEW, rx: a * VIEW, ry: b * VIEW, "class": cls,
        transform: "rotate(" + (sm.th * 180 / Math.PI) + " " + P[0] * VIEW + " " + P[1] * VIEW + ")" });
    }
    function circle(r, cls) {
      var P = st.pts[st.sel];
      return el("svg:circle", { cx: P[0] * VIEW, cy: P[1] * VIEW, r: r * VIEW, "class": cls });
    }
    function axes(a, b) {
      var P = st.pts[st.sel], c = Math.cos(sm.th), s = Math.sin(sm.th);
      return [[a * c, a * s], [-b * s, b * c]].map(function (v) {
        return el("svg:line", { x1: (P[0] - v[0]) * VIEW, y1: (P[1] - v[1]) * VIEW,
          x2: (P[0] + v[0]) * VIEW, y2: (P[1] + v[1]) * VIEW, "class": "sms-axis" });
      });
    }

    function draw() {
      var P = st.pts, s = sm, i0 = st.sel;
      [gFill, gLines, gShapes, gDots].forEach(function (g) { while (g.firstChild) g.removeChild(g.firstChild); });
      s.nb.forEach(function (j) {
        if (j === i0) return;
        gLines.appendChild(el("svg:line", { x1: P[i0][0] * VIEW, y1: P[i0][1] * VIEW,
          x2: P[j][0] * VIEW, y2: P[j][1] * VIEW, "class": "sms-link" }));
        gShapes.appendChild(el("svg:circle", { cx: P[j][0] * VIEW, cy: P[j][1] * VIEW, r: 7.5,
          "class": "sms-ring" + ((st.step === 0 && j === s.nb[s.nb.length - 1]) || (st.step === 3 && j === s.far) ? " sms-ring-key" : "") }));
      });
      if (st.step === 0) gShapes.appendChild(circle(s.h, "sms-outline"));
      if (st.step === 1) {
        gShapes.appendChild(ellipse(s.s1, s.s2raw || 1e-6, "sms-outline"));
        axes(s.s1, s.s2raw).forEach(function (l) { gShapes.appendChild(l); });
      }
      if (st.step === 2) {
        gShapes.appendChild(ellipse(s.s1, s.s2raw || 1e-6, "sms-outline sms-ghost"));
        gShapes.appendChild(ellipse(s.s1, s.s2, "sms-outline"));
        axes(s.s1, s.s2).forEach(function (l) { gShapes.appendChild(l); });
      }
      if (st.step === 3) {
        gShapes.appendChild(ellipse(s.s1, s.s2, "sms-outline sms-ghost"));
        gShapes.appendChild(ellipse(s.a, s.b, "sms-outline"));
      }
      if (st.step === 4) {
        gShapes.appendChild(ellipse(s.a, s.b, "sms-outline sms-ghost"));
        gShapes.appendChild(circle(s.h, "sms-outline sms-ghost sms-ghost-alt"));
        gShapes.appendChild(ellipse(s.va, s.vb, "sms-outline"));
      }
      P.forEach(function (q, i) {
        var act = i === i0;
        gDots.appendChild(el("svg:circle", { cx: q[0] * VIEW, cy: q[1] * VIEW, r: act ? 6.5 : 4.5,
          "class": act ? "sms-dot sms-active" : "sms-dot" }));
      });
    }

    function nums(pairs) {
      while (cardNums.firstChild) cardNums.removeChild(cardNums.firstChild);
      pairs.forEach(function (p) {
        cardNums.appendChild(el("div", {}, [el("span", { text: p[0] }), el("b", { text: p[1] })]));
      });
    }

    function card() {
      var s = sm, K = s.nb.length, r = RATIOS[st.ratio];
      cardTitle.textContent = STEPS[st.step].title;
      if (st.step === 0) {
        cardText.textContent = "Find the K nearest neighbours of the particle (it counts itself). The smoothing length h is the distance to the K-th, ringed in bold. The isotropic kernel is the disc of radius h: q is the Euclidean distance divided by h, the same in every direction.";
        cardMath.textContent = "q = |x \u2212 x\u1D62| / h";
        nums([["K", String(K)], ["h", fmt(s.h)], ["area \u03C0h\u00B2", fmt(Math.PI * s.h * s.h)]]);
      } else if (st.step === 1) {
        cardText.textContent = "The covariant kernel takes its shape from the neighbours. Their second-moment tensor \u03A3 about the particle measures how they spread in each direction. Its eigenvectors give the axes of the ellipse, the square roots of its eigenvalues their lengths \u03C3\u2081 \u2265 \u03C3\u2082.";
        cardMath.textContent = "\u03A3 = (1/K) \u03A3\u2C7C (x\u2C7C \u2212 x\u1D62)(x\u2C7C \u2212 x\u1D62)\u1D40";
        nums([["\u03C3\u2081", fmt(s.s1)], ["\u03C3\u2082", fmt(s.s2raw)], ["\u03C3\u2081 / \u03C3\u2082", s.s2raw > 0 ? (s.s1 / s.s2raw).toFixed(1) : "\u221E"]]);
      } else if (st.step === 2) {
        cardText.textContent = s.clamped
          ? "The ellipse is thinner than ratio_max allows, so its minor axis is widened to \u03C3\u2081 / ratio_max (dashed: before). This keeps kernels of particles on a line from collapsing to zero width."
          : "The minor axis may not be shorter than \u03C3\u2081 / ratio_max. Here the ellipse is wide enough and nothing changes: lower ratio_max, or drag the neighbours onto a line, to see the clamp act.";
        cardMath.textContent = "\u03C3\u2082 \u2190 max(\u03C3\u2082, \u03C3\u2081 / ratio_max)";
        nums([["ratio_max", String(r)], ["\u03C3\u2082", fmt(s.s2)], ["clamped", s.clamped ? "yes" : "no"]]);
      } else if (st.step === 3) {
        cardText.textContent = "Measured in units of the ellipse, each neighbour has a Mahalanobis distance \u03B6. The ellipse is scaled by the largest one, \u03B6_max, so that it just reaches the farthest neighbour (ringed in bold) and encloses all K. Now q is the Mahalanobis distance: it grows slowly along the filament and quickly across it.";
        cardMath.textContent = "H = \u03B6_max \u03A3^\u00BD,  q = |H\u207B\u00B9(x \u2212 x\u1D62)|";
        nums([["\u03B6_max", s.zeta.toFixed(2)], ["a", fmt(s.a)], ["b", fmt(s.b)]]);
      } else {
        cardText.textContent = "With volume_preserving=True, the ellipse keeps its shape but is rescaled to the area of the isotropic disc (dashed circle). The kernel then has the same volume, and so the same peak height, as the isotropic one; only its shape follows the neighbours.";
        cardMath.textContent = "a\u2032 b\u2032 = h\u00B2";
        nums([["a\u2032", fmt(s.va)], ["b\u2032", fmt(s.vb)], ["\u221A(a\u2032b\u2032) = h", fmt(Math.sqrt(s.va * s.vb))]]);
      }
    }

    update();
  }

  function init() {
    document.querySelectorAll(".smudgy-smoothing-demo:not([data-mounted])").forEach(function (root) {
      root.setAttribute("data-mounted", "");
      mount(root);
    });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
