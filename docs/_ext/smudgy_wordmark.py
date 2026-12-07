"""Render the package name as a styled word instead of inline code.

Sources keep writing ``smudgy`` as inline code (`smudgy` in Markdown); every
literal whose text is exactly "smudgy" becomes
``<span class="smudgy-name">smudgy</span>`` (styled in _static/custom.css).
Qualified names such as ``smudgy.pointcloud`` stay code.
"""

from docutils import nodes
from sphinx.transforms import SphinxTransform

NAME = "smudgy"


class SmudgyWordmark(SphinxTransform):
    default_priority = 500

    def apply(self, **kwargs):
        for node in list(self.document.findall(nodes.literal)):
            if node.astext() == NAME and not isinstance(node.parent, nodes.reference):
                node.replace_self(nodes.inline(NAME, NAME, classes=["smudgy-name"]))


def setup(app):
    app.add_transform(SmudgyWordmark)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
