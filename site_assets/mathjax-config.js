/* MathJax 3 configuration for pymdownx.arithmatex in generic mode.
 * Arithmatex converts $...$ / $$...$$ in the Markdown into \(...\) / \[...\]
 * wrapped in .arithmatex spans, so only those delimiters are needed here.
 * Lessons use \operatorname, \mathbf, \boldsymbol, \top, \hat, \tfrac ... all
 * covered by the default TeX input packages (ams, boldsymbol are autoloaded). */
window.MathJax = {
  tex: {
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
    processEnvironments: true,
    tags: "none"
  },
  options: {
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex"
  }
};

/* Material's instant navigation swaps page content without a reload;
 * re-typeset whenever a new page is shown. */
document$.subscribe(function () {
  if (window.MathJax && MathJax.typesetPromise) {
    MathJax.startup.output.clearCache && MathJax.startup.output.clearCache();
    MathJax.typesetClear && MathJax.typesetClear();
    MathJax.texReset && MathJax.texReset();
    MathJax.typesetPromise();
  }
});
