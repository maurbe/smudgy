"""Compare the widgets' results and their gradients with smudgy.diff.

    python check_smudgy.py   # needs node, smudgy and quadrants
"""

import json
import os
import subprocess

import numpy as np

import smudgy as sm
import smudgy.diff

here = os.path.dirname(os.path.abspath(__file__))
cases = json.loads(
    subprocess.check_output(["node", os.path.join(here, "check.js"), "--json"])
)
worst = 0.0
for case in cases:
    s = case["s"]
    structure = s["structure"]
    fields = np.array(s["f"], dtype=np.float32)
    for name, js in (("total", case["total"]), ("frozen", case["frozen"])):
        pc = sm.PointCloud(
            positions=np.array(s["pts"]), weights=np.array(s["m"]),
            backend="quadrants", arch="cpu", verbose=False,
        )
        pc.compute_smoothing(num_neighbors=s["K"], structure=structure)
        pc.compute_density(s["kernel"], structure)
        value, pullback = smudgy.diff.interpolate(
            pc, fields, np.array([s["q"]]), structure=structure,
            freeze_smoothing=name == "frozen",
        )
        grads = pullback(np.ones_like(value))
        pairs = {"value": (js["value"], value), "positions": (js["positions"], grads["positions"]),
                 "weights": (js["weights"], grads["weights"]), "fields": (js["fields"], grads["fields"]),
                 "query": (js["query"], grads["query_positions"])}
        if name == "frozen":  # d/dsize = trace(gradient * H)
            if structure == "isotropic":
                size = grads["smoothing_lengths"] * pc.smoothing.smoothing_lengths
            else:
                size = np.einsum("nij,nij->n", grads["smoothing_tensors"], pc.smoothing.smoothing_tensors)
            pairs["size"] = (js["size"], size)
        for key, (a, b) in pairs.items():
            a, b = np.ravel(a), np.ravel(b)
            error = np.abs(a - b).max() / np.abs(b).max()
            worst = max(worst, error)
            if error > 1e-3:
                print("MISMATCH", structure, s["kernel"], name, key, error)
print(f"interpolation: {len(cases)} cases, largest relative difference to smudgy.diff: {worst:.1e}")

# One cell of a map. The widget samples it at 6 x 6 points; smudgy integrates
# the kernels over the cells of a fine grid, so the two agree to a few percent.
FINE = 32
cases = json.loads(
    subprocess.check_output(["node", os.path.join(here, "check.js"), "--json-cell"])
)
for case in cases:
    s, js = case["s"], case["total"]
    pc = sm.PointCloud(
        positions=np.array(s["pts"]), weights=np.array(s["m"]),
        backend="quadrants", arch="cpu", verbose=False,
    )
    pc.compute_smoothing(num_neighbors=s["K"], structure=s["structure"])
    grid, pullback = smudgy.diff.deposit(
        pc, fields=None, averaged=False, gridnums=8 * FINE, kernel_name=s["kernel"],
        structure=s["structure"], extent=[[0, 1], [0, 1]],
    )
    cell = np.zeros_like(grid)
    cell[4 * FINE : 5 * FINE, 4 * FINE : 5 * FINE] = 1
    grads = pullback(cell)
    errors = {"value": abs(js["value"] / (grid * cell).sum() - 1)}
    for key in ("positions", "weights"):
        errors[key] = np.abs(np.array(js[key]) - grads[key]).max() / np.abs(grads[key]).max()
    print("cell:", s["structure"], s["kernel"], {k: f"{v:.1e}" for k, v in errors.items()})
