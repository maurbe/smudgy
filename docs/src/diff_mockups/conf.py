"""Mockup site: the real docs theme with interactive gradient widgets.

    cd docs/src/diff_mockups && sphinx-build -b html . ../../_build/diff_mockups

Not part of the docs (docs/conf.py excludes src/). To adopt a widget, copy its
script, smudgy-diff-core.js and smudgy-diff.css to docs/_static, list them in
docs/conf.py and put its <div> on a page.
"""

import os
import runpy

_docs = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_main = runpy.run_path(os.path.join(_docs, "conf.py"))
globals().update({k: v for k, v in _main.items() if not k.startswith("__")})

import sys  # noqa: E402

sys.path.insert(0, os.path.join(_docs, "_ext"))

exclude_patterns = ["_build"]
html_title = "smudgy gradient widgets (mockups)"
html_static_path = [os.path.join(_docs, "_static"), "_static"]
html_css_files = [*_main["html_css_files"], "smudgy-diff.css"]
html_js_files = [
    *_main["html_js_files"],
    "smudgy-diff-core.js",
    "smudgy-diff-knobs.js",
    "smudgy-diff-sensitivity.js",
    "smudgy-diff-descent.js",
]
