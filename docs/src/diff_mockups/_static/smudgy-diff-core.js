/* Shared maths and helpers of the smudgy gradient widgets.
 *
 * A small reverse-mode autodiff tape and, on top of it, smudgy's 2D formulas:
 * smoothing (isotropic, covariant), density, interpolation and a deposited
 * cell. The gradients are total derivatives with constant neighbours, as in
 * smudgy.diff. No DOM access at load time: check.js runs this file in node.
 */
(function (global) {
  "use strict";

  // ---- tape -------------------------------------------------------------
  function Tape() { this.v = []; this.p = []; }
  Tape.prototype = {
    node: function (value, parents) { this.v.push(value); this.p.push(parents || null); return this.v.length - 1; },
    leaf: function (value) { return this.node(value); },
    add: function (a, b) { return this.node(this.v[a] + this.v[b], [a, 1, b, 1]); },
    sub: function (a, b) { return this.node(this.v[a] - this.v[b], [a, 1, b, -1]); },
    mul: function (a, b) { return this.node(this.v[a] * this.v[b], [a, this.v[b], b, this.v[a]]); },
    div: function (a, b) {
      var q = this.v[a] / this.v[b];
      return this.node(q, [a, 1 / this.v[b], b, -q / this.v[b]]);
    },
    scale: function (a, c) { return this.node(c * this.v[a], [a, c]); },
    sqrt: function (a) { var r = Math.sqrt(this.v[a]); return this.node(r, [a, r > 0 ? 0.5 / r : 0]); },
    grad: function (out) {
      var g = new Float64Array(this.v.length);
      g[out] = 1;
      for (var i = out; i >= 0; i--) {
        var p = this.p[i];
        if (!p || g[i] === 0) continue;
        for (var k = 0; k < p.length; k += 2) g[p[k]] += g[i] * p[k + 1];
      }
      return g;
    }
  };

  // ---- kernels ------------------------------------------------------------
  // 2D profiles with support 1, as functions of u^2: [W, dW/d(u^2)].
  var KERNELS = {
    wendland_c4: function (u2) {
      var u = Math.sqrt(u2), t = 1 - u, t5 = Math.pow(t, 5), c = 9 / Math.PI;
      return [c * t5 * t * (1 + 6 * u + 35 / 3 * u2), -c * 28 / 3 * (1 + 5 * u) * t5];
    },
    wendland_c2: function (u2) {
      var u = Math.sqrt(u2), t = 1 - u, t3 = t * t * t, c = 7 / Math.PI;
      return [c * t3 * t * (1 + 4 * u), -c * 10 * t3];
    },
    cubic_spline: function (u2) {
      var u = Math.sqrt(u2), t = 1 - u, c = 40 / (7 * Math.PI);
      return u < 0.5 ? [c * (1 - 6 * u2 + 6 * u2 * u), c * (9 * u - 6)] : [c * 2 * t * t * t, -c * 3 * t * t / u];
    }
  };

  /* Deposition stretches a kernel to support * h, interpolation shrinks it so
     that it ends at h (see PointCloud.deposit and PointCloud.interpolate). */
  var SUPPORT = { wendland_c4: 2, wendland_c2: 2, cubic_spline: 1 };
  function stretch(s) { return s.output === "interpolate" ? 1 : SUPPORT[s.kernel]; }

  function nearest(pts, q, K, self) {
    var d = pts.map(function (p, j) {
      var dx = p[0] - q[0], dy = p[1] - q[1];
      return { j: j, r2: j === self ? -1 : dx * dx + dy * dy };
    });
    d.sort(function (a, b) { return a.r2 - b.r2; });
    return d.slice(0, Math.min(K, d.length)).map(function (o) { return o.j; });
  }

  /* One evaluation. s: { pts, m, f, size, q, K, structure, kernel,
     output: "interpolate" | "mass" | "mean", cell, freezeSmoothing }.
     size[j] multiplies the smoothing length (or tensor) of particle j, 1 by
     default. Quantities are only computed for the particles that need them. */
  function evaluate(s, wantGrad) {
    var T = new Tape(), W = KERNELS[s.kernel], N = s.pts.length, RATIO2 = 1e4, i;
    var X = [], Y = [], M = [], F = [], S = [];
    for (i = 0; i < N; i++) {
      X.push(T.leaf(s.pts[i][0])); Y.push(T.leaf(s.pts[i][1])); M.push(T.leaf(s.m[i]));
      F.push(T.leaf(s.f[i])); S.push(T.leaf(s.size ? s.size[i] : 1));
    }
    var qx = T.leaf(s.q[0]), qy = T.leaf(s.q[1]);
    var one = T.leaf(1), nbs = [], metrics = [], rhos = [];

    function neighbours(j) { return nbs[j] || (nbs[j] = nearest(s.pts, s.pts[j], s.K, j)); }

    /* H^-2 (three components) and 1 / det H of particle j */
    function metric(j) {
      if (metrics[j]) return metrics[j];
      var nb = neighbours(j), a, b, c, inv;
      if (s.structure === "isotropic") {
        var k = nb[nb.length - 1], ex = T.sub(X[k], X[j]), ey = T.sub(Y[k], Y[j]);
        a = c = inv = T.div(one, T.add(T.mul(ex, ex), T.mul(ey, ey)));
        b = T.leaf(0);
      } else {
        var dx = [], dy = [], sw = T.leaf(0), xx = T.leaf(0), xy = T.leaf(0), yy = T.leaf(0);
        nb.forEach(function (n, l) {
          dx[l] = T.sub(X[n], X[j]); dy[l] = T.sub(Y[n], Y[j]);
          var wx = T.mul(M[n], dx[l]);
          sw = T.add(sw, M[n]);
          xx = T.add(xx, T.mul(wx, dx[l])); xy = T.add(xy, T.mul(wx, dy[l]));
          yy = T.add(yy, T.mul(T.mul(M[n], dy[l]), dy[l]));
        });
        xx = T.div(xx, sw); xy = T.div(xy, sw); yy = T.div(yy, sw);
        var tr = T.add(xx, yy), eps = T.scale(tr, 1e-7);
        xx = T.add(xx, eps); yy = T.add(yy, eps);
        // eigenvalues; the axis ratio is limited to 100
        var half = T.scale(T.add(xx, yy), 0.5), dif = T.scale(T.sub(xx, yy), 0.5);
        var root = T.sqrt(T.add(T.mul(dif, dif), T.mul(xy, xy)));
        var l1 = T.add(half, root), l2 = T.sub(half, root);
        if (T.v[l2] < T.v[l1] / RATIO2) {
          var low = T.scale(l1, 1 / RATIO2), widen = T.div(T.sub(l1, low), T.sub(l1, l2));
          var shift = T.sub(low, T.mul(l2, widen));
          xx = T.add(T.mul(xx, widen), shift); yy = T.add(T.mul(yy, widen), shift); xy = T.mul(xy, widen);
        }
        var det = T.sub(T.mul(xx, yy), T.mul(xy, xy));
        a = T.div(yy, det); c = T.div(xx, det); b = T.scale(T.div(xy, det), -1);
        var zeta2 = -1;
        nb.forEach(function (n, l) {
          var z = quad(a, b, c, dx[l], dy[l]);
          if (zeta2 < 0 || T.v[z] > T.v[zeta2]) zeta2 = z;
        });
        a = T.div(a, zeta2); b = T.div(b, zeta2); c = T.div(c, zeta2);
        inv = T.div(one, T.mul(zeta2, T.sqrt(det)));
      }
      if (s.freezeSmoothing) { a = T.leaf(T.v[a]); b = T.leaf(T.v[b]); c = T.leaf(T.v[c]); inv = T.leaf(T.v[inv]); }
      var s2 = T.scale(T.mul(S[j], S[j]), stretch(s) * stretch(s));
      return (metrics[j] = [T.div(a, s2), T.div(b, s2), T.div(c, s2), T.div(inv, s2)]);
    }

    function quad(a, b, c, dx, dy) {
      return T.add(T.add(T.mul(a, T.mul(dx, dx)), T.mul(c, T.mul(dy, dy))), T.scale(T.mul(b, T.mul(dx, dy)), 2));
    }

    /* kernel of particle `owner` for an offset, or -1 outside its support */
    function kernel(owner, dx, dy) {
      var g = metric(owner), u2 = quad(g[0], g[1], g[2], dx, dy);
      if (T.v[u2] >= 1) return -1;
      var w = W(Math.max(T.v[u2], 0));
      return T.mul(T.node(w[0], [u2, w[1]]), g[3]);
    }

    function density(j) {
      if (rhos[j] !== undefined) return rhos[j];
      var rho = T.leaf(0);
      neighbours(j).forEach(function (n) {
        var w = kernel(j, T.sub(X[n], X[j]), T.sub(Y[n], Y[j]));
        if (w >= 0) rho = T.add(rho, T.mul(M[n], w));
      });
      return (rhos[j] = rho);
    }

    var out = T.leaf(0), qnb = [];
    if (s.output === "interpolate") {
      qnb = nearest(s.pts, s.q, s.K, -1);
      qnb.forEach(function (j) {
        var w = kernel(j, T.sub(qx, X[j]), T.sub(qy, Y[j]));
        if (w >= 0) out = T.add(out, T.mul(T.div(T.mul(M[j], F[j]), density(j)), w));
      });
    } else { // a square cell of width s.cell around q, sampled at n x n points
      var n = 6, da = s.cell * s.cell / (n * n), top = T.leaf(0), P = [];
      for (i = 0; i < n * n; i++) {
        P.push([T.leaf(s.q[0] + ((i % n + 0.5) / n - 0.5) * s.cell),
          T.leaf(s.q[1] + ((Math.floor(i / n) + 0.5) / n - 0.5) * s.cell)]);
      }
      for (var j = 0; j < N; j++) {
        var share = -1;
        P.forEach(function (p) {
          var w = kernel(j, T.sub(p[0], X[j]), T.sub(p[1], Y[j]));
          if (w >= 0) share = share < 0 ? w : T.add(share, w);
        });
        if (share < 0) continue;
        var mass = T.scale(T.mul(M[j], share), da);
        out = T.add(out, mass);
        if (s.output === "mean") top = T.add(top, T.mul(mass, F[j]));
      }
      if (s.output === "mean") out = T.v[out] > 0 ? T.div(top, out) : top;
    }

    var res = { value: T.v[out], neighbours: qnb };
    if (wantGrad) {
      var g = T.grad(out), pick = function (ids) { return ids.map(function (k) { return g[k]; }); };
      res.positions = X.map(function (k, l) { return [g[k], g[Y[l]]]; });
      res.weights = pick(M); res.fields = pick(F); res.size = pick(S);
      res.query = [g[qx], g[qy]];
    }
    return res;
  }

  /* Kernel ellipse of particle j (axes a >= b, angle) for drawing. */
  function ellipse(s, j) {
    var nb = nearest(s.pts, s.pts[j], s.K, j), size = stretch(s) * (s.size ? s.size[j] : 1), P = s.pts[j];
    var rel = nb.map(function (n) { return [s.pts[n][0] - P[0], s.pts[n][1] - P[1]]; });
    if (s.structure === "isotropic") {
      var e = rel[rel.length - 1], h = size * Math.hypot(e[0], e[1]);
      return { a: h, b: h, th: 0 };
    }
    var xx = 0, xy = 0, yy = 0, w = 0;
    nb.forEach(function (n, l) {
      var m = s.m[n], d = rel[l];
      w += m; xx += m * d[0] * d[0]; xy += m * d[0] * d[1]; yy += m * d[1] * d[1];
    });
    xx /= w; xy /= w; yy /= w;
    var half = (xx + yy) / 2, root = Math.hypot((xx - yy) / 2, xy);
    var a = Math.sqrt(half + root), b = Math.max(Math.sqrt(Math.max(half - root, 0)), a / 100);
    var th = 0.5 * Math.atan2(2 * xy, xx - yy), c = Math.cos(th), si = Math.sin(th), z = 0;
    rel.forEach(function (d) { z = Math.max(z, Math.hypot((d[0] * c + d[1] * si) / a, (-d[0] * si + d[1] * c) / b)); });
    return { a: size * z * a, b: size * z * b, th: th };
  }

  // ---- isotropic map with hand-written adjoint (many cells) ----------------
  // h is the kernel radius here, twice the smoothing length
  function depositMap(pts, m, K, g) {
    var W = KERNELS.wendland_c4, map = new Float64Array(g * g), h = [], last = [];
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
    var W = KERNELS.wendland_c4, d = depositMap(pts, m, K, g), loss = 0, n = g * g;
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

  // ---- data -----------------------------------------------------------------
  function random(seed) { return function () { seed = (seed * 16807) % 2147483647; return seed / 2147483647; }; }

  /* The filament of the Quick start demo in a sparse background, with a
     field that rises from the lower left to the upper right. */
  function particles() {
    var rnd = random(7), pts = [], i, j, t;
    for (i = 0; i < 22; i++) {
      t = i / 21;
      pts.push([0.15 + 0.7 * t + 0.03 * (rnd() - 0.5),
        0.25 + 0.45 * t + 0.12 * Math.sin(t * 5) + 0.04 * (rnd() - 0.5)]);
    }
    for (i = 0; i < 5; i++) for (j = 0; j < 5; j++) pts.push([(i + 0.2 + 0.6 * rnd()) / 5, (j + 0.2 + 0.6 * rnd()) / 5]);
    return {
      pts: pts,
      m: pts.map(function () { return 1; }),
      f: pts.map(function (p) { return Math.round(100 * (0.5 + 0.4 * (p[0] - p[1]) + 0.3 * (rnd() - 0.5))) / 100; }),
      size: pts.map(function () { return 1; })
    };
  }

  // ---- DOM ------------------------------------------------------------------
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

  function signed(x) {
    var a = Math.abs(x);
    if (a < 5e-7) return "0";
    return (x < 0 ? "\u2212" : "+") + (a >= 100 ? a.toFixed(0) : a >= 0.01 ? a.toPrecision(3) : a.toExponential(1).replace("-", "\u2212"));
  }

  /* Segmented buttons. options: [[value, label], ...] */
  function segments(label, options, onpick) {
    var btns = options.map(function (o) {
      return el("button", { type: "button", "class": "smd-seg", "aria-pressed": "false", text: o[1],
        onclick: function () { onpick(o[0]); } });
    });
    return {
      node: el("div", { "class": "smd-field", role: "group", "aria-label": label }, [
        el("span", { "class": "smd-label", text: label }), el("div", { "class": "smd-segs" }, btns)]),
      show: function (value, enabled) {
        btns.forEach(function (b, i) {
          b.setAttribute("aria-pressed", String(options[i][0] === value));
          b.disabled = !!enabled && enabled.indexOf(options[i][0]) < 0;
        });
      }
    };
  }
  function slider(label, min, max, step, oninput) {
    var out = el("output"), input = el("input", { type: "range", min: min, max: max, step: step, "aria-label": label,
      oninput: function () { oninput(+input.value); } });
    return {
      node: el("label", { "class": "smd-field smd-range" }, [el("span", { "class": "smd-label" }, [label + " ", out]), input]),
      show: function (v) { input.value = v; out.textContent = v; }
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

  var VIRIDIS = [[68, 1, 84], [71, 45, 123], [59, 82, 139], [44, 114, 142], [33, 145, 140],
    [40, 174, 128], [94, 201, 98], [173, 220, 48], [253, 231, 37]];
  function viridisRGB(t) {
    var z = 8 * t, k = Math.min(7, Math.floor(z)), f = z - k;
    return [0, 1, 2].map(function (c) { return Math.round(VIRIDIS[k][c] + f * (VIRIDIS[k + 1][c] - VIRIDIS[k][c])); });
  }
  function viridis(t) { return "rgb(" + viridisRGB(t).join(",") + ")"; }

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

  function mountAll(selector, mount) {
    function init() {
      document.querySelectorAll(selector + ":not([data-mounted])").forEach(function (root) {
        root.setAttribute("data-mounted", "");
        root.classList.add("smudgy-demo");
        mount(root);
      });
    }
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
    else init();
  }

  var api = { evaluate: evaluate, ellipse: ellipse, depositMap: depositMap, mapLoss: mapLoss, particles: particles,
    random: random, KERNELS: Object.keys(KERNELS), el: el, clear: clear, signed: signed, segments: segments,
    slider: slider, checkbox: checkbox, codePanel: codePanel, pointer: pointer, hit: hit, viridis: viridis, viridisRGB: viridisRGB, arrow: arrow, mountAll: mountAll };
  global.SmudgyDiff = api;
  if (typeof module !== "undefined") module.exports = api;
})(typeof window !== "undefined" ? window : globalThis);
