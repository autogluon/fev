// Fills each <div class="fev-leaderboard" data-benchmark="..."> with the leaderboard rendered from the results on main
// (scripts/render_leaderboards.py, published next to the versioned docs at <site root>/leaderboards/ on every change
// to benchmarks/), so every docs version shows the current leaderboard.
(function () {
  const script = document.currentScript;
  function fill() {
    // this file is <site root>/<version>/javascripts/leaderboards.js
    const root = new URL("../../leaderboards/", script.src);
    document.querySelectorAll(".fev-leaderboard[data-benchmark]").forEach(function (el) {
      const name = el.dataset.benchmark;
      fetch(new URL(name + ".html", root), { cache: "no-cache" })
        .then(function (r) {
          if (!r.ok) throw new Error(r.status);
          return r.text();
        })
        .then(function (html) {
          el.innerHTML = html;
        })
        .catch(function () {
          el.innerHTML =
            '<p>The leaderboard could not be loaded. The results are in <a href="https://github.com/autogluon/fev/tree/main/benchmarks">benchmarks/</a>.</p>';
        });
    });
  }
  document.readyState === "loading" ? document.addEventListener("DOMContentLoaded", fill) : fill();
})();
