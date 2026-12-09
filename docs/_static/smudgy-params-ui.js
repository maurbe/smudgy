/* Parameter hover-cards for keyword arguments in Python code blocks.
 *
 * Data: window.SMUDGY_PARAMS, generated at build time from the PointCloud
 * docstrings by docs/_ext/smudgy_params.py. A keyword argument such as
 * `num_neighbors=` becomes a card only when it sits inside a call to a
 * documented PointCloud method (pc.global_setup(...), sm.PointCloud(...)),
 * so np.random.normal(size=...) and friends are left alone.
 *
 * Hover or focus shows the card, click/tap toggles it, Escape closes it.
 */
(function () {
  "use strict";

  function contentRoot() {
    var r = document.documentElement.dataset.content_root;
    if (r !== undefined) return r;
    return (window.DOCUMENTATION_OPTIONS && DOCUMENTATION_OPTIONS.URL_ROOT) || "";
  }

  /* The name of the call whose argument list contains `offset` in `text`. */
  function enclosingCall(text, offset) {
    var depth = 0;
    for (var i = offset - 1; i >= 0; i--) {
      var ch = text[i];
      if (ch === ")" || ch === "]" || ch === "}") depth++;
      else if (ch === "(" || ch === "[" || ch === "{") {
        if (depth === 0) {
          if (ch !== "(") return null;
          var m = /([A-Za-z_]\w*)\s*$/.exec(text.slice(0, i));
          return m ? m[1] : null;
        }
        depth--;
      }
    }
    return null;
  }

  function nextNonSpace(node) {
    var n = node.nextSibling;
    while (n && n.nodeType === 3 && !n.textContent.trim()) n = n.nextSibling;
    return n;
  }

  var card = null, owner = null, hideTimer = null;

  function buildCard() {
    card = document.createElement("div");
    card.className = "smudgy-param-card";
    card.setAttribute("role", "tooltip");
    card.id = "smudgy-param-card";
    card.hidden = true;
    card.addEventListener("mouseenter", function () { clearTimeout(hideTimer); });
    card.addEventListener("mouseleave", scheduleHide);
    document.body.appendChild(card);
    document.addEventListener("keydown", function (e) { if (e.key === "Escape") hide(); });
    document.addEventListener("click", function (e) {
      if (owner && !card.contains(e.target) && e.target !== owner) hide();
    });
    window.addEventListener("resize", function () { if (owner) place(owner); });
  }

  function place(token) {
    var r = token.getBoundingClientRect();
    var w = Math.min(380, document.documentElement.clientWidth - 16);
    card.style.width = w + "px";
    var left = Math.max(8, Math.min(r.left, document.documentElement.clientWidth - w - 8));
    card.style.left = left + window.scrollX + "px";
    card.style.top = r.bottom + window.scrollY + 6 + "px";
  }

  function show(token) {
    clearTimeout(hideTimer);
    var info = token._smudgyParam;
    card.textContent = "";
    var head = document.createElement("div");
    head.className = "smudgy-param-head";
    var name = document.createElement("code");
    name.textContent = info.name;
    head.appendChild(name);
    if (info.type) {
      var type = document.createElement("span");
      type.textContent = info.type;
      head.appendChild(type);
    }
    var body = document.createElement("p");
    body.innerHTML = info.html; // generated from our own docstrings at build time
    var link = document.createElement("a");
    link.href = contentRoot() + SMUDGY_PARAMS.page + ".html#" + info.anchor;
    link.textContent = info.method + " →";
    card.appendChild(head);
    card.appendChild(body);
    card.appendChild(link);
    if (owner && owner !== token) owner.removeAttribute("aria-describedby");
    owner = token;
    token.setAttribute("aria-describedby", card.id);
    card.hidden = false;
    place(token);
  }

  function hide() {
    clearTimeout(hideTimer);
    if (owner) owner.removeAttribute("aria-describedby");
    owner = null;
    if (card) card.hidden = true;
  }

  function scheduleHide() {
    clearTimeout(hideTimer);
    hideTimer = setTimeout(hide, 200);
  }

  function annotate(pre) {
    var methods = SMUDGY_PARAMS.methods, text = pre.textContent, offset = 0, found = [];
    var walker = document.createTreeWalker(pre, NodeFilter.SHOW_TEXT);
    var starts = new Map();
    while (walker.nextNode()) {
      var t = walker.currentNode;
      if (t.parentNode.classList && t.parentNode.classList.contains("n")) starts.set(t.parentNode, offset);
      offset += t.textContent.length;
    }
    starts.forEach(function (start, span) {
      var eq = nextNonSpace(span);
      if (!eq || eq.nodeType !== 1 || eq.textContent !== "=" || !eq.classList.contains("o")) return;
      var call = enclosingCall(text, start);
      var entry = call && methods[call];
      var param = entry && entry.params[span.textContent];
      if (!param) return;
      found.push([span, {
        name: span.textContent, type: param.type, html: param.html, anchor: entry.anchor,
        method: call === "PointCloud" ? "PointCloud()" : "PointCloud." + call + "()"
      }]);
    });
    found.forEach(function (f) {
      var span = f[0];
      span._smudgyParam = f[1];
      span.classList.add("smudgy-param");
      span.setAttribute("tabindex", "0");
      span.setAttribute("role", "button");
      span.setAttribute("aria-label", f[1].name + ": show parameter description");
      span.addEventListener("mouseenter", function () { show(span); });
      span.addEventListener("mouseleave", scheduleHide);
      span.addEventListener("focus", function () { show(span); });
      span.addEventListener("blur", scheduleHide);
      span.addEventListener("click", function (e) {
        e.stopPropagation();
        if (owner === span && !card.hidden) hide(); else show(span);
      });
    });
  }

  function init() {
    if (!window.SMUDGY_PARAMS || !SMUDGY_PARAMS.methods) return;
    var blocks = document.querySelectorAll("div.highlight-python div.highlight pre, div.highlight-ipython3 div.highlight pre, div.highlight-default div.highlight pre");
    if (!blocks.length) return;
    buildCard();
    blocks.forEach(annotate);
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
