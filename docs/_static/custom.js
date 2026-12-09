/* Inject a GitHub icon link next to Furo's theme toggle button.
   Furo renders two .theme-toggle-container elements in the DOM at all
   times (one in the mobile header, one above the article content on
   desktop) and shows/hides between them purely via CSS media queries,
   so a single loop here covers both layouts without extra logic. */
document.addEventListener("DOMContentLoaded", () => {
  const GITHUB_URL = "https://github.com/maurbe/smudgy/";
  const GITHUB_ICON_SVG = `<svg viewBox="0 0 16 16" fill="currentColor" aria-hidden="true">
    <path fill-rule="evenodd" d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0 0 16 8c0-4.42-3.58-8-8-8z"></path>
  </svg>`;

  document.querySelectorAll(".theme-toggle-container").forEach((container) => {
    const link = document.createElement("a");
    link.href = GITHUB_URL;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.className = "smudgy-github-link";
    link.setAttribute("aria-label", "View source on GitHub");
    link.innerHTML = GITHUB_ICON_SVG;
    // Rightmost of the icon group (after view/edit/theme-toggle/toc-icon).
    container.parentElement.appendChild(link);
  });
});

/* Show the nav/toc scrollbars while scrolling (see custom.css). */
document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".sidebar-scroll, .toc-scroll").forEach((el) => {
    let timer;
    el.addEventListener(
      "scroll",
      () => {
        el.classList.add("is-scrolling");
        clearTimeout(timer);
        timer = setTimeout(() => el.classList.remove("is-scrolling"), 800);
      },
      { passive: true },
    );
  });
});

/* After copying the install command, point to the MPI requirement: the one
   step people tend to miss. Only for code blocks containing
   "pip install smudgy"; the hint disappears after a few seconds.
   Capture phase: copybutton swaps the button's icon on success, which would
   detach event.target before a bubbling listener sees it. */
document.addEventListener("click", (event) => {
  const button = event.target.closest(".copybtn");
  if (!button) return;
  const block = button.closest("div[class*='highlight-']");
  if (!block || !block.textContent.includes("pip install smudgy")) return;
  if (block.nextElementSibling?.classList.contains("smudgy-copy-hint")) return;

  const onInstallPage = !!document.getElementById("mpi-support");
  const root = document.documentElement.dataset.content_root ?? "";
  const hint = document.createElement("p");
  hint.className = "smudgy-copy-hint";
  hint.setAttribute("role", "status");
  hint.innerHTML =
    'Copied. smudgy needs an MPI library installed first: <a href="' +
    (onInstallPage ? "#mpi-support" : root + "start/install.html#mpi-support") +
    '">MPI support</a>.';
  block.after(hint);
  setTimeout(() => hint.remove(), 8000);
}, true);

/* Quick start: in the "Your first script" code, a comment "# 1 text" gets a
   numbered badge (CSS ::before, so it is not part of the copied text) that
   matches the steps list next to it; the copied comment is "# text". */
document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".smudgy-steps .highlight .c1").forEach((span) => {
    const m = /^# (\d) (.*)$/.exec(span.textContent);
    if (!m) return;
    span.dataset.step = m[1];
    span.classList.add("smudgy-step");
    span.textContent = "# " + m[2];
  });
});
