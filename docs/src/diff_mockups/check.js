/* node check.js: gradients of smudgy-diff-core.js against finite differences.
   node check.js --json: values and gradients for check_smudgy.py. */
const D = require("./_static/smudgy-diff-core.js");
const base = (o) => Object.assign(D.particles(), { q: [0.47, 0.52], K: 8, structure: "isotropic",
  kernel: "wendland_c4", output: "interpolate", cell: 0.1 }, o);
const cases = [];
for (const output of ["interpolate", "mass", "mean"]) for (const structure of ["isotropic", "covariant"])
  for (const kernel of D.KERNELS) cases.push({ output, structure, kernel });

if (process.argv.includes("--json")) {
  console.log(JSON.stringify(cases.filter((c) => c.output === "interpolate").map((c) => {
    const s = base(c); s.m = s.m.map((_, i) => 1 + 0.3 * Math.sin(i));
    return { s, total: D.evaluate(s, true), frozen: D.evaluate({ ...s, freezeSmoothing: true }, true) };
  })));
  process.exit();
}

if (process.argv.includes("--json-cell")) {
  console.log(JSON.stringify(cases.filter((c) => c.output === "mass").map((c) => {
    const s = base({ ...c, q: [0.5625, 0.5625], cell: 0.125 });
    return { s, total: D.evaluate(s, true) };
  })));
  process.exit();
}

let worst = 0;
function compare(name, exact, up, down, e, scale) {
  const err = Math.abs((up - down) / (2 * e) - exact) / scale;
  worst = Math.max(worst, err);
  if (err > 1e-4) console.log("MISMATCH", name, exact, (up - down) / (2 * e));
}
for (const c of cases) {
  const s = base(c); s.m = s.m.map((_, i) => 1 + 0.3 * Math.sin(i));
  const g = D.evaluate(s, true), e = 1e-6, f = () => D.evaluate(s).value;
  const nudge = (arr, k, exact, name, scale) => {
    const v = arr[k]; arr[k] = v + e; const up = f(); arr[k] = v - e; const down = f(); arr[k] = v;
    compare(`${c.output} ${c.structure} ${c.kernel} ${name}`, exact, up, down, e, scale);
  };
  const top = (a) => Math.max(1e-6, ...a.flat().map(Math.abs));
  s.pts.forEach((p, i) => [0, 1].forEach((a) => nudge(p, a, g.positions[i][a], `x${i},${a}`, top(g.positions))));
  s.m.forEach((_, i) => { nudge(s.m, i, g.weights[i], `m${i}`, top(g.weights)); nudge(s.f, i, g.fields[i], `f${i}`, top(g.fields));
    nudge(s.size, i, g.size[i], `s${i}`, top(g.size)); });
  if (c.output === "interpolate") [0, 1].forEach((a) => nudge(s.q, a, g.query[a], `q${a}`, top(g.query)));
}
{ // map loss
  const s = base({}), G = 32, t = new Float64Array(G * G).fill(20), e = 1e-6;
  const L = () => D.mapLoss(s.pts, s.m, 8, G, t).loss, g = D.mapLoss(s.pts, s.m, 8, G, t);
  s.pts.forEach((p, i) => [0, 1].forEach((a) => { const v = p[a]; p[a] = v + e; const u = L(); p[a] = v - e; const d = L(); p[a] = v;
    compare(`map x${i},${a}`, g.positions[i][a], u, d, e, Math.max(...g.positions.flat().map(Math.abs))); }));
  s.m.forEach((v, i) => { s.m[i] = v + e; const u = L(); s.m[i] = v - e; const d = L(); s.m[i] = v;
    compare(`map m${i}`, g.weights[i], u, d, e, Math.max(...g.weights.map(Math.abs))); });
}
console.log(`${cases.length + 1} cases, largest error relative to the largest gradient: ${worst.toExponential(1)}`);
process.exit(worst > 1e-4 ? 1 : 0);
