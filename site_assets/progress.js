/* IOAI Guide — lesson progress tracking (vanilla JS, no login).
 *
 * State: localStorage["ioai-progress"] = {"<lesson-slug>": true, ...}
 *  - lesson pages carry <div class="lesson-progress" data-lesson-id="slug">
 *  - the home page carries <div id="progress-summary">
 *  - completed lessons get a "✓ " prefix in the left navigation
 * Works with Material's instant navigation via document$.subscribe.
 */
(function () {
  "use strict";
  var KEY = "ioai-progress";
  var lessonsCache = null;

  function load() {
    try { return JSON.parse(localStorage.getItem(KEY) || "{}") || {}; }
    catch (e) { return {}; }
  }
  function save(state) {
    try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) { /* private mode */ }
  }
  function isDone(slug) { return load()[slug] === true; }
  function setDone(slug, done) {
    var s = load();
    if (done) s[slug] = true; else delete s[slug];
    save(s);
  }

  /* assets/ directory of the site, derived from this script's own <script src>. */
  function assetsBase() {
    var scripts = document.getElementsByTagName("script");
    for (var i = 0; i < scripts.length; i++) {
      var src = scripts[i].getAttribute("src") || "";
      if (/assets\/progress\.js(\?.*)?$/.test(src)) {
        return new URL(src.replace(/progress\.js.*$/, ""), document.baseURI).href;
      }
    }
    return new URL("assets/", document.baseURI).href;
  }
  function siteRoot() { return new URL("..", assetsBase()).href; }

  function fetchLessons(cb) {
    if (lessonsCache) { cb(lessonsCache); return; }
    fetch(assetsBase() + "lessons.json").then(function (r) { return r.json(); })
      .then(function (data) { lessonsCache = data; cb(data); })
      .catch(function () { cb([]); });
  }

  /* slug of a page URL = last path segment (use_directory_urls) */
  function slugFromHref(href) {
    try {
      var parts = new URL(href, document.baseURI).pathname.split("/").filter(Boolean);
      return parts.length ? parts[parts.length - 1].replace(/\.html$/, "") : "";
    } catch (e) { return ""; }
  }

  /* ---------------------------------------------------------------- lesson box */
  function renderLessonBox() {
    var box = document.querySelector(".lesson-progress");
    if (!box) return;
    var slug = box.getAttribute("data-lesson-id");
    box.innerHTML = "";
    var label = document.createElement("label");
    var cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = isDone(slug);
    var text = document.createElement("span");
    text.textContent = cb.checked ? "Lesson complete" : "Mark lesson complete";
    cb.addEventListener("change", function () {
      setDone(slug, cb.checked);
      text.textContent = cb.checked ? "Lesson complete" : "Mark lesson complete";
      box.classList.toggle("is-done", cb.checked);
      markNav();
    });
    label.appendChild(cb);
    label.appendChild(text);
    box.appendChild(label);
    box.classList.toggle("is-done", cb.checked);
  }

  /* ---------------------------------------------------------------- home summary */
  function renderSummary() {
    var el = document.getElementById("progress-summary");
    if (!el) return;
    fetchLessons(function (lessons) {
      var state = load();
      var total = lessons.length;
      var done = lessons.filter(function (l) { return state[l.slug]; }).length;
      var pct = total ? Math.round(100 * done / total) : 0;
      var chapters = {};
      lessons.forEach(function (l) {
        var c = chapters[l.chapter] || (chapters[l.chapter] = { done: 0, total: 0 });
        c.total++;
        if (state[l.slug]) c.done++;
      });
      var html = '<p class="progress-headline"><strong>' + done + " / " + total +
        " lessons complete</strong> (" + pct + "%)</p>" +
        '<div class="progress-bar" role="progressbar" aria-valuenow="' + pct +
        '" aria-valuemin="0" aria-valuemax="100"><div class="progress-bar__fill" style="width:' +
        pct + '%"></div></div><ul class="progress-chapters">';
      Object.keys(chapters).forEach(function (name) {
        var c = chapters[name];
        html += "<li><span>" + name + "</span><span>" + c.done + " / " + c.total + "</span></li>";
      });
      html += "</ul>";
      if (done === 0) {
        html += '<p class="progress-hint">Open any lesson and tick <em>Mark lesson complete</em> to start tracking. ' +
          "Progress is stored only in this browser.</p>";
      } else {
        var next = lessons.filter(function (l) { return !state[l.slug]; })[0];
        if (next) {
          html += '<p class="progress-hint">Next up: <a href="' + siteRoot() + next.url + '">' + next.title + "</a></p>";
        } else {
          html += '<p class="progress-hint">All lessons done — time for the mock contest in the study plan.</p>';
        }
      }
      html += '<p><button class="md-button progress-reset" type="button">Reset progress</button></p>';
      el.innerHTML = html;
      el.querySelector(".progress-reset").addEventListener("click", function () {
        if (confirm("Clear all lesson progress stored in this browser?")) {
          save({});
          renderSummary();
          markNav();
        }
      });
    });
  }

  /* ---------------------------------------------------------------- nav ticks */
  function markNav() {
    var state = load();
    var links = document.querySelectorAll(".md-nav a.md-nav__link, .md-tabs a");
    links.forEach(function (a) {
      var slug = slugFromHref(a.getAttribute("href") || "");
      var done = slug && state[slug] === true;
      var tick = a.querySelector(".progress-tick");
      if (done && !tick) {
        tick = document.createElement("span");
        tick.className = "progress-tick";
        tick.textContent = "\u2713 ";
        a.insertBefore(tick, a.firstChild);
      } else if (!done && tick) {
        tick.remove();
      }
    });
  }

  function init() {
    renderLessonBox();
    renderSummary();
    markNav();
  }

  if (typeof document$ !== "undefined" && document$.subscribe) {
    document$.subscribe(init);
  } else if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
