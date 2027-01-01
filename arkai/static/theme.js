// Theme bootstrap: runs before the stylesheets paint so the correct theme is
// applied without a flash. Kept in its own file so the GUI's Content-Security
// Policy can forbid inline scripts.
(function () {
  var mode = 'dark';
  try {
    var stored = localStorage.getItem('arkai-gui-theme');
    if (stored === 'light' || stored === 'auto' || stored === 'dark') mode = stored;
  } catch (_e) {}
  var resolved = mode;
  if (mode === 'auto') {
    resolved = window.matchMedia && window.matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark';
  }
  document.documentElement.dataset.theme = resolved;
  document.documentElement.dataset.themeMode = mode;
  var dark = document.getElementById('hljs-dark'),
    light = document.getElementById('hljs-light');
  if (dark && light) {
    dark.disabled = resolved === 'light';
    light.disabled = resolved !== 'light';
  }
})();
