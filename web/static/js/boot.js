/* Runs in <head> before the first paint: set the theme and the language from this browser's storage.
   Theme: "system" (default), "light" or "dark". Language: "zh-TW" (default) or "en". */
"use strict";
(function () {
  var root = document.documentElement;
  var theme = "system", lang = "zh-TW";
  try {
    theme = localStorage.getItem("cmr.theme") || "system";
    lang = localStorage.getItem("cmr.lang") || "zh-TW";
  } catch (e) { /* storage blocked: use the defaults */ }
  if (["system", "light", "dark"].indexOf(theme) < 0) theme = "system";
  if (["zh-TW", "en"].indexOf(lang) < 0) lang = "zh-TW";
  var media = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;
  function apply(choice) {
    var dark = choice === "dark" || (choice === "system" && media && media.matches);
    root.setAttribute("data-theme", dark ? "dark" : "light");
    root.setAttribute("data-theme-choice", choice);
  }
  apply(theme);
  root.setAttribute("lang", lang);
  if (media && media.addEventListener) {
    media.addEventListener("change", function () {
      if (root.getAttribute("data-theme-choice") === "system") apply("system");
    });
  }
  window.cmrSetTheme = function (choice) {
    if (["system", "light", "dark"].indexOf(choice) < 0) return;
    try { localStorage.setItem("cmr.theme", choice); } catch (e) { /* keep for this page only */ }
    apply(choice);
  };
})();
