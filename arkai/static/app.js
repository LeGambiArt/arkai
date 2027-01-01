/* Arkai GUI frontend */
'use strict';

const params = new URLSearchParams(location.search);
/* ---------- auth token (URL fragment -> sessionStorage; never sent in a URL) ---------- */
// Mutating requests must present the per-instance token that `arkai gui
// workspace`/`arkai gui session` append as #token=... The fragment never
// reaches the server in a request URL; we consume it once, keep it in
// sessionStorage (tab-scoped), and scrub the address bar.
(function consumeAuthToken() {
  const fragment = new URLSearchParams(location.hash.slice(1));
  const token = fragment.get('token');
  if (token) {
    try {
      sessionStorage.setItem('arkai-token', token);
    } catch (_) {
      /* storage unavailable; header simply won't be sent */
    }
    history.replaceState(null, '', location.pathname + location.search);
  }
})();

const authToken = (() => {
  try {
    return sessionStorage.getItem('arkai-token') || '';
  } catch (_) {
    return '';
  }
})();

function unauthorizedToast() {
  showToast('Not authorized. Open the GUI with `arkai gui workspace` to get an authorized tab.', {
    type: 'error',
  });
}
// Wrap fetch so every mutating request carries the token header and a 401
// surfaces one clear hint. GETs pass through untouched.
const rawFetch = window.fetch.bind(window);
window.fetch = function arkaiAuthorizedFetch(input, init) {
  const method = ((init && init.method) || 'GET').toUpperCase();
  if (method !== 'POST' && method !== 'PUT' && method !== 'DELETE') {
    return rawFetch(input, init);
  }
  const headers = new Headers((init && init.headers) || undefined);
  if (authToken && !headers.has('X-Arkai-Token')) headers.set('X-Arkai-Token', authToken);
  const nextInit = Object.assign({}, init, { headers });
  return rawFetch(input, nextInit).then((res) => {
    if (res.status === 401) unauthorizedToast();
    return res;
  });
};

const tilesEl = document.getElementById('tiles');
const connEl = document.getElementById('conn');
const dialog = document.getElementById('new-session-dialog');
const form = document.getElementById('new-session-form');
const projectInput = document.getElementById('ns-project');
const agentSelect = document.getElementById('ns-agent');
const nameInput = document.getElementById('ns-name');
const sandboxInput = document.getElementById('ns-sandbox');
const resetInput = document.getElementById('ns-reset');
const configBox = document.getElementById('ns-config');
const startBtn = document.getElementById('ns-start');
const cancelBtn = document.getElementById('ns-cancel');
const browseBtn = document.getElementById('ns-browse');
const newBtn = document.getElementById('new-session-btn');
const projectConfigBtn = document.getElementById('ns-project-config');
const projectConfigNote = document.getElementById('ns-project-config-note');
// Mount the shared volumes block (from #volume-list-template) into a dialog
// mount point and return the elements the volume list wiring needs.
function mountVolumeList(mountId) {
  const mount = document.getElementById(mountId);
  const template = document.getElementById('volume-list-template');
  mount.append(template.content.cloneNode(true));
  return {
    list: mount.querySelector('.ns-volumes'),
    error: mount.querySelector('.ns-volumes-error'),
    addButton: mount.querySelector('.ns-add-volume'),
    menu: mount.querySelector('.ns-add-menu'),
  };
}
const nsVolumeEls = mountVolumeList('ns-volumes-mount');
const pdVolumeEls = mountVolumeList('pd-volumes-mount');
const tileTemplate = document.getElementById('tile-template');

const sessions = new Map(); // id -> {tile, term, fitAddon, eventSource, status, panes[], activePane} (agent sessions only)
const dockState = new Map(); // sessionId -> 'left' | 'right' | 'top' | 'bottom'; insertion order = dock order per edge
let activeId = null;
const PANE_GAP = 4;
const CLOSE_ICON = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18"/></svg>';
/* ---------- workspace (URL-scoped by token; server registry is authoritative) ---------- */
const workspaceFromUrl = params.get('workspace') || '';
const WORKSPACE_MAX_LENGTH = 80;
const workspaceNameEl = document.getElementById('workspace-name');
const workspaceNewBtn = document.getElementById('workspace-new');
const workspaceDialog = document.getElementById('workspace-dialog');
const workspaceForm = document.getElementById('workspace-form');
const workspaceInput = document.getElementById('workspace-input');
const workspaceCancelBtn = document.getElementById('workspace-cancel');
const workspaceNewDialog = document.getElementById('workspace-new-dialog');
const workspaceNewForm = document.getElementById('workspace-new-form');
const workspaceNewInput = document.getElementById('workspace-new-input');
const workspaceNewCancelBtn = document.getElementById('workspace-new-cancel');

function sanitizeWorkspace(value) {
  if (typeof value !== 'string') return null;
  const name = value.trim();
  if (!name || name.length > WORKSPACE_MAX_LENGTH) return null;
  for (const ch of name) {
    const code = ch.codePointAt(0);
    if (code < 32 || code === 127) return null;
  }
  return name;
}

let currentWorkspaceToken = '';
let currentWorkspaceName = 'Workspace';

function renderWorkspace() {
  workspaceNameEl.textContent = currentWorkspaceName;
  workspaceNameEl.title = `Workspace: ${currentWorkspaceName} — click to rename`;
  workspaceNameEl.setAttribute('aria-label', `Workspace: ${currentWorkspaceName}. Activate to rename workspace.`);
  document.title = `Arkai - ${currentWorkspaceName}`;
}
function workspaceUrl(workspaceToken) {
  const url = new URL(location.pathname, location.origin);
  url.search = '';
  url.searchParams.set('workspace', workspaceToken);
  return url.toString();
}
workspaceNameEl.addEventListener('click', () => {
  workspaceInput.value = currentWorkspaceName;
  workspaceDialog.showModal();
  workspaceInput.focus();
  workspaceInput.select();
});
workspaceCancelBtn.addEventListener('click', () => workspaceDialog.close());
workspaceForm.addEventListener('submit', async (ev) => {
  ev.preventDefault();
  const requested = sanitizeWorkspace(workspaceInput.value);
  if (!requested) {
    workspaceInput.focus();
    return;
  }
  if (requested === currentWorkspaceName) {
    workspaceDialog.close();
    return;
  }
  try {
    const { res, body } = await fetchJSON('/api/workspaces', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ token: currentWorkspaceToken, name: requested }),
    });
    if (!res.ok) {
      showToast((body && body.error) || 'Could not rename workspace', { type: 'error' });
      if (res.status === 404) {
        location.reload();
      }
      return;
    }
    currentWorkspaceName = (body && body.workspace && body.workspace.name) || requested;
    renderWorkspace();
    workspaceDialog.close();
  } catch (err) {
    showToast(`Could not rename workspace: ${err}`, { type: 'error' });
  }
});
workspaceNewBtn.addEventListener('click', () => {
  workspaceNewInput.value = '';
  workspaceNewDialog.showModal();
  workspaceNewInput.focus();
});
workspaceNewCancelBtn.addEventListener('click', () => workspaceNewDialog.close());
workspaceNewForm.addEventListener('submit', async (ev) => {
  ev.preventDefault();
  const requested = sanitizeWorkspace(workspaceNewInput.value);
  if (!requested) {
    workspaceNewInput.focus();
    return;
  }
  try {
    const { res, body } = await fetchJSON('/api/workspaces', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: requested }),
    });
    if (!res.ok) {
      showToast((body && body.error) || 'Could not create workspace', { type: 'error' });
      return;
    }
    const created = body && body.workspace;
    if (!created || typeof created.token !== 'string') {
      showToast('Invalid response from the server', { type: 'error' });
      return;
    }
    workspaceNewDialog.close();
    // noopener makes window.open return null even on success; the handle is not usable.
    window.open(workspaceUrl(created.token), '_blank', 'noopener');
  } catch (err) {
    showToast(`Could not create workspace: ${err}`, { type: 'error' });
  }
});

// The URL parameter is the only source; the server registry is authoritative.
// No URL token: open (creating if needed) the default workspace.
async function bootstrapWorkspace() {
  let entry = null;
  if (workspaceFromUrl) {
    try {
      const { res, body } = await fetchJSON('/api/workspaces', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ token: workspaceFromUrl }),
      });
      if (res.ok && body && body.workspace) {
        entry = body.workspace;
      } else if (res.status === 404) {
        showToast('Workspace not found; opened the default workspace');
      } else {
        showToast((body && body.error) || 'Could not open workspace', { type: 'error' });
      }
    } catch (err) {
      showToast(`Could not open workspace: ${err}`, { type: 'error' });
    }
  }
  if (!entry) {
    try {
      const { res, body } = await fetchJSON('/api/workspaces', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: '{}',
      });
      if (res.ok && body && body.workspace) entry = body.workspace;
      else showToast((body && body.error) || 'Could not open workspace', { type: 'error' });
    } catch (err) {
      showToast(`Could not open workspace: ${err}`, { type: 'error' });
    }
  }
  if (entry) {
    currentWorkspaceToken = entry.token;
    currentWorkspaceName = entry.name;
  }
  if (workspaceFromUrl && workspaceFromUrl !== currentWorkspaceToken) {
    const url = new URL(location.pathname, location.origin);
    url.searchParams.set('workspace', currentWorkspaceToken);
    history.replaceState(null, '', url.pathname + url.search);
  }
  renderWorkspace();
}

/* ---------- theme (dark / light / auto) ---------- */
const THEME_KEY = 'arkai-gui-theme';
const THEME_ORDER = ['dark', 'light', 'auto']; // cycle order from the button
const XTERM_THEMES = {
  // dark replicates xterm.js 5.5.0 built-in defaults exactly (background
  // #000000, foreground #ffffff, cursor #ffffff, cursorAccent #000000,
  // selectionBackground rgba(255,255,255,0.3)) so tiles look unchanged.
  dark: {
    background: '#000000',
    foreground: '#ffffff',
    cursor: '#ffffff',
    cursorAccent: '#000000',
    selectionBackground: 'rgba(255, 255, 255, 0.3)',
  },
  light: {
    background: '#ffffff',
    foreground: '#1f2328',
    cursor: '#1f2328',
    cursorAccent: '#ffffff',
    selectionBackground: 'rgba(31, 35, 40, 0.18)',
  },
};
const colorSchemeQuery = window.matchMedia ? window.matchMedia('(prefers-color-scheme: light)') : null;

function getThemeMode() {
  try {
    const m = localStorage.getItem(THEME_KEY);
    if (m === 'light' || m === 'auto' || m === 'dark') return m;
  } catch (_) {
    /* storage blocked: keep session-only mode */
  }
  return 'dark';
}
function resolveTheme(mode) {
  if (mode === 'auto') return colorSchemeQuery && colorSchemeQuery.matches ? 'light' : 'dark';
  return mode;
}
function applyTheme(mode) {
  const resolved = resolveTheme(mode);
  document.documentElement.dataset.theme = resolved;
  document.documentElement.dataset.themeMode = mode;
  const dark = document.getElementById('hljs-dark'),
    light = document.getElementById('hljs-light');
  if (dark && light) {
    dark.disabled = resolved === 'light';
    light.disabled = resolved !== 'light';
  }
  const termTheme = XTERM_THEMES[resolved];
  for (const [, entry] of sessions) {
    if (!entry) continue;
    for (const pane of entry.panes || []) {
      if (pane.term) {
        try {
          pane.term.options.theme = termTheme;
        } catch (_) {
          /* disposed */
        }
      }
    }
  }
  try {
    if (promptTerm) promptTerm.options.theme = termTheme;
  } catch (_) {
    /* not declared yet (load) or disposed */
  }
  const btn = document.getElementById('theme-btn');
  if (btn) {
    const label = mode === 'auto' ? `auto (${resolved})` : mode;
    btn.title = `Theme: ${label} — click to cycle dark → light → auto`;
    btn.setAttribute('aria-label', `Theme: ${label}. Activate to cycle theme.`);
  }
}
function cycleTheme() {
  const next = THEME_ORDER[(THEME_ORDER.indexOf(getThemeMode()) + 1) % THEME_ORDER.length];
  try {
    localStorage.setItem(THEME_KEY, next);
  } catch (_) {
    /* keep in-memory */
  }
  applyTheme(next);
}
if (colorSchemeQuery) {
  colorSchemeQuery.addEventListener('change', () => {
    if (getThemeMode() === 'auto') applyTheme('auto');
  });
}
document.getElementById('theme-btn').addEventListener('click', cycleTheme);
applyTheme(getThemeMode());
/* ---------- full screen toggle ---------- */
const fullscreenBtn = document.getElementById('fullscreen-btn');
const fullscreenSupported = !!document.documentElement.requestFullscreen;
function isFullscreen() {
  return !!document.fullscreenElement;
}
// While fullscreen and a session terminal pane has keyboard focus, ask
// Chromium to lock Escape to the page (Keyboard Lock API) so the terminal
// receives it (vi, etc.) instead of the browser consuming it to leave
// fullscreen. Chromium keeps an escape hatch: long-pressing Esc still exits
// fullscreen. Outside this situation Escape keeps its browser meaning
// (exit fullscreen). Firefox/Safari do not support the API, so there Esc
// always exits fullscreen first — no page-side interception exists.
const escapeLockSupported = !!(navigator.keyboard && typeof navigator.keyboard.lock === 'function');
let escapeLockActive = false; // best-effort record of our lock state
let escapeLockQueue = Promise.resolve();
function terminalPaneFocused() {
  const el = document.activeElement;
  return !!(el && el.closest && el.closest('.pane .term-host'));
}
// Transitions are serialized through a promise queue: each queued pass
// recomputes the desired state from scratch, so a rapid focus change or
// fullscreen toggle converges to the correct final state instead of
// interleaving lock()/unlock() calls.
function syncEscapeLock() {
  escapeLockQueue = escapeLockQueue
    .then(async () => {
      const shouldLock = !!document.fullscreenElement && escapeLockSupported && terminalPaneFocused();
      try {
        if (shouldLock === escapeLockActive) return;
        if (shouldLock) {
          await navigator.keyboard.lock(['Escape']);
          escapeLockActive = true;
        } else {
          await navigator.keyboard.unlock();
          escapeLockActive = false;
        }
      } catch (_) {
        escapeLockActive = false; // lock unavailable/denied: default browser behavior stands
      }
    })
    .catch(() => {});
}
function updateFullscreenBtn() {
  const active = isFullscreen();
  document.documentElement.dataset.fullscreen = active ? 'true' : 'false';
  if (!fullscreenBtn) return;
  const label = active ? 'Exit full screen' : 'Enter full screen';
  fullscreenBtn.title = label;
  fullscreenBtn.setAttribute('aria-label', `${label}. Activate to toggle.`);
}
async function toggleFullscreen() {
  try {
    if (isFullscreen()) {
      await document.exitFullscreen();
    } else {
      await document.documentElement.requestFullscreen();
    }
  } catch (err) {
    showToast(`Full screen unavailable: ${(err && err.message) || err}`, { type: 'error' });
  }
}
if (fullscreenBtn) {
  if (!fullscreenSupported) {
    fullscreenBtn.disabled = true;
    fullscreenBtn.title = 'Full screen is not supported by this browser';
    fullscreenBtn.setAttribute('aria-label', 'Full screen is not supported by this browser');
  } else {
    fullscreenBtn.addEventListener('click', toggleFullscreen);
  }
}
document.addEventListener('fullscreenchange', () => {
  updateFullscreenBtn();
  syncEscapeLock();
});
document.addEventListener('focusin', () => {
  syncEscapeLock();
});
updateFullscreenBtn();
document.addEventListener('focusout', () => {
  syncEscapeLock();
});

function setActive(id) {
  if (activeId === id) return;
  for (const [sid, s] of sessions) s.tile.classList.toggle('active', sid === id);
  activeId = id;
}

// Focus the entry's active pane (the agent pane by default). Falls back to
// the first live pane if the active one was closed.
function focusActivePane(entry) {
  if (!entry) return;
  const pane = entry.activePane && entry.panes.includes(entry.activePane) ? entry.activePane : entry.panes[0];
  if (pane && pane.term) {
    try {
      pane.term.focus();
    } catch (_) {
      /* disposed */
    }
  }
  syncEscapeLock();
}

// Ctrl+Alt+Arrow is ours by definition (macOS swallows plain Ctrl+Arrow; GNOME
// swallows Ctrl+Alt, see docs). Shift/Meta variants stay with xterm.
function isNavCombo(e) {
  return (
    ['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(e.key) &&
    e.ctrlKey &&
    e.altKey &&
    !e.shiftKey &&
    !e.metaKey
  );
}
// Ctrl+Alt+T opens a terminal pane in the active tile (same as the tile's
// terminal button). Matched on the produced character like the other combos;
// AltGraph is rejected so AltGr+T (where AltGr is delivered as Ctrl+Alt) keeps
// its typing meaning.
function isTerminalCombo(e) {
  if (e.key !== 't' && e.key !== '†') return false; // '†' is macOS Option+T
  if (!e.ctrlKey || !e.altKey) return false;
  if (e.shiftKey || e.metaKey) return false;
  if (typeof e.getModifierState === 'function' && e.getModifierState('AltGraph')) return false;
  return true;
}
// Ctrl+Alt+] / Ctrl+Alt+[ cycle panes inside a split tile (pane order, wrapping).
// Same namespace as the tile navigation combo; browsers and GNOME leave these alone.
// Matched on the character the active keymap produces, not the physical key:
// On Linux/X11, getModifierState('AltGraph') distinguishes real AltGr from held
// Ctrl+Alt; on Windows browsers cannot tell them apart, so text produced via an
// AltGr mapping wins (typing, not cycling). macOS has no AltGr; Option+[/] yield
// typographic quotes, and only those glyphs are accepted there.
const PANE_CYCLE_FORWARD = new Set([']', '”', '’']); // ']' + macOS Option-translated glyphs
const PANE_CYCLE_BACKWARD = new Set(['[', '“', '‘']); // '[' + macOS Option-translated glyphs
function paneCycleDirection(e) {
  const fwd = PANE_CYCLE_FORWARD.has(e.key);
  const back = PANE_CYCLE_BACKWARD.has(e.key);
  if (!fwd && !back) return 0;
  if (!e.ctrlKey || !e.altKey) return 0;
  if (typeof e.getModifierState === 'function' && e.getModifierState('AltGraph')) return 0;
  if (e.metaKey) return 0;
  return fwd ? 1 : -1;
}
function isPaneCycleCombo(e) {
  return paneCycleDirection(e) !== 0;
}
// The agent TUIs (pi-tui for pi and omp, opencode/opentui) bind Shift+Enter to
// "insert newline". xterm.js has no Kitty keyboard protocol / modifyOtherKeys
// support, so it maps keyCode 13 to CR and drops Shift: the TUI sees a submit
// instead of a newline. Post the modifyOtherKeys sequence straight to the PTY.
function isShiftEnter(e) {
  return (
    (e.type === 'keydown' || e.type === 'keypress') &&
    e.key === 'Enter' &&
    e.shiftKey &&
    !e.ctrlKey &&
    !e.altKey &&
    !e.metaKey
  );
}
const SHIFT_ENTER_SEQUENCE = '\x1b[27;2;13~'; // CSI 27;2;13~ = modifyOtherKeys Shift+Enter

// Last pointer position in viewport CSS coordinates, refreshed by pointermove. We do NOT
// use screenX/screenY here: their multi-monitor coordinate conventions differ across
// browsers on macOS, and mixing them with Quartz coordinates teleported the pointer to
// the wrong display. The warp translates the OS cursor by the same viewport delta, which
// is convention-free. Scroll/resize invalidates the pointer→viewport mapping: without a
// fresh pointermove we no longer know where the pointer is, so the warp is skipped
// (keyboard focus still moves).
let lastPointerPos = null;
// Timestamp until which pointer-driven focus changes (focus follows mouse) are ignored.
// Set by keyboard navigation: browsers fire pointerover/pointermove as a result of
// the OS warp (or with no pointer event at all), and those must not yank focus back
// to the tile under the pointer. Suppression is lifted by pointer movement that is
// not the programmatic warp, or by the timeout.
const MOUSE_FOCUS_SUPPRESS_MS = 750;
const WARP_ECHO_TOLERANCE_PX = 3;
let mouseFocusSuppressedUntil = 0;
// Expected viewport positions of pending keyboard-nav warps. pointermove
// events landing on one of these are programmatic echoes, not the user, so
// they must not lift the focus-follow-mouse suppression. Entries expire with
// the suppression window, so rapid consecutive navigations are covered and the
// list stays bounded.
let warpEchoTargets = []; // [{x, y, until}]
function pruneWarpEchoes(now) {
  warpEchoTargets = warpEchoTargets.filter((t) => t.until > now);
}
function suppressMouseFocus(target) {
  const now = performance.now();
  mouseFocusSuppressedUntil = now + MOUSE_FOCUS_SUPPRESS_MS;
  pruneWarpEchoes(now);
  if (target) warpEchoTargets.push({ x: target.x, y: target.y, until: mouseFocusSuppressedUntil });
}
function liftMouseFocusSuppression() {
  mouseFocusSuppressedUntil = 0;
}
function mouseFocusSuppressed() {
  return performance.now() < mouseFocusSuppressedUntil;
}
window.addEventListener(
  'pointermove',
  (e) => {
    const pos = { x: e.clientX, y: e.clientY };
    const now = performance.now();
    if (now < mouseFocusSuppressedUntil) {
      pruneWarpEchoes(now);
      if (warpEchoTargets.some((t) => Math.hypot(pos.x - t.x, pos.y - t.y) <= WARP_ECHO_TOLERANCE_PX)) {
        lastPointerPos = pos; // programmatic warp echo; keep focus on the keyboard-selected tile
        return;
      }
      // Movement away from every pending warp target (or any movement when no
      // warp was scheduled) means the user is back in mouse control.
      liftMouseFocusSuppression();
    }
    lastPointerPos = pos;
  },
  true,
);
window.addEventListener(
  'scroll',
  () => {
    lastPointerPos = null;
  },
  true,
);
window.addEventListener('resize', () => {
  lastPointerPos = null;
});

// Directional tile navigation: direction from top-left corners (per spec), nearest by
// primary-axis distance with secondary-axis penalty; pointer warps to the new tile's center.
const ARROW_DIRS = {
  ArrowRight: { sign: 'x', primary: 1, secondary: 'y' },
  ArrowLeft: { sign: 'x', primary: -1, secondary: 'y' },
  ArrowDown: { sign: 'y', primary: 1, secondary: 'x' },
  ArrowUp: { sign: 'y', primary: -1, secondary: 'x' },
};
function navigateToTile(key) {
  const cur = activeId ? sessions.get(activeId) : null;
  const tiles = [...tilesEl.querySelectorAll('.tile')];
  if (!cur || tiles.length < 2) return;
  const curRect = cur.tile.getBoundingClientRect();
  const d = ARROW_DIRS[key];
  let best = null,
    bestScore = Infinity;
  for (const tile of tiles) {
    if (tile === cur.tile) continue;
    const r = tile.getBoundingClientRect();
    const primary = d.sign === 'x' ? r.left - curRect.left : r.top - curRect.top;
    if (d.primary > 0 ? primary <= 1 : primary >= -1) continue; // must lie strictly in that direction
    const secondary = d.sign === 'x' ? r.top - curRect.top : r.left - curRect.left;
    const score = Math.abs(primary) + 2 * Math.abs(secondary);
    if (score < bestScore) {
      bestScore = score;
      best = tile;
    } // strict < keeps DOM order on ties
  }
  if (!best) return; // grid edge: no-op (key already swallowed by preventDefault)
  const id = best.dataset.sessionId;
  const r = best.getBoundingClientRect();
  const center = { x: r.left + r.width / 2, y: r.top + r.height / 2 };
  const willWarp = !!lastPointerPos;
  suppressMouseFocus(willWarp ? center : null);
  setActive(id);
  focusActivePane(sessions.get(id));
  if (!willWarp) return; // pointer position unknown (page hasn't seen it move): focus moved, pointer stays
  // Warp the OS pointer to the target's center. Send a viewport-relative DELTA from the
  // last known pointer position: translating by the same offset on every platform avoids
  // relying on screenX/screenY conventions (they differ across browsers on macOS
  // multi-monitor setups and were warping the pointer to the wrong display).
  const dx = center.x - lastPointerPos.x;
  const dy = center.y - lastPointerPos.y;
  fetch('/api/mouse/warp', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ dx, dy, scale: window.devicePixelRatio || 1 }),
  })
    .then((res) => {
      // Only the echo case: still suppressed means no user pointermove happened
      // since the navigation. Align the tracked position with the OS pointer; if
      // the user already moved, suppression lifted and their position wins.
      if (res.ok && mouseFocusSuppressed()) lastPointerPos = center;
    })
    .catch(() => console.warn('mouse warp failed: pointer left in place'));
}

// Capture-phase delegation on the grid: runs before any target handler can
// stopPropagation, covers mouse trips and keyboard focus alike.
function tileIdFromEvent(e) {
  const t = e.target && e.target.closest ? e.target.closest('.tile') : null;
  return t ? t.dataset.sessionId : null;
}
['pointerdown', 'mousedown', 'focusin'].forEach((type) => {
  tilesEl.addEventListener(
    type,
    (e) => {
      const id = tileIdFromEvent(e);
      if (id) setActive(id);
    },
    true,
  );
});

// Focus follows mouse: pointer entering a tile makes it active and focuses its terminal.
tilesEl.addEventListener('pointerover', (e) => {
  const tile = e.target && e.target.closest ? e.target.closest('.tile') : null;
  if (!tile) return;
  if (e.relatedTarget && tile.contains(e.relatedTarget)) return; // moving inside the tile
  if (drag) return; // never change focus mid-drag (ghost is pointer-events:none)
  if (mouseFocusSuppressed()) return; // keyboard nav owns focus until the pointer moves
  const id = tile.dataset.sessionId;
  setActive(id);
  focusActivePane(sessions.get(id));
});

/* ---------- drag to dock ---------- */

let drag = null; // { id, tile, pointerId, startX, startY, active, candidate }
let ghostEl = null;
let previewEl = null;

function ensureDragElements() {
  if (!ghostEl) {
    ghostEl = document.createElement('div');
    ghostEl.className = 'drag-ghost';
    ghostEl.hidden = true;
    tilesEl.appendChild(ghostEl);
  }
  if (!previewEl) {
    previewEl = document.createElement('div');
    previewEl.className = 'dock-preview';
    previewEl.hidden = true;
    tilesEl.appendChild(previewEl);
  }
}

// Edge candidate for pointer position p vs the #tiles bounding rect.
function edgeCandidate(px, py) {
  const r = tilesEl.getBoundingClientRect();
  const dists = { left: px - r.left, right: r.right - px, top: py - r.top, bottom: r.bottom - py };
  let best = null,
    bestDist = Infinity;
  for (const edge of ['left', 'right', 'top', 'bottom']) {
    if (dists[edge] < bestDist) {
      bestDist = dists[edge];
      best = edge;
    }
  }
  return bestDist <= EDGE_ZONE ? best : null;
}

// Rect the dragged tile would occupy if docked to `candidate`, in #tiles-local coords.
function trialDockRect(id, candidate) {
  const trials = [...tilesEl.querySelectorAll('.tile')];
  const trialDocks = new Map(dockState);
  trialDocks.delete(id);
  trialDocks.set(id, candidate);
  const map = computeAssignments(trials, trialDocks);
  for (const [tile, r] of map) {
    if (tile.dataset.sessionId === id) {
      return { x: r.x + GAP / 2, y: r.y + GAP / 2, w: Math.max(0, r.w - GAP), h: Math.max(0, r.h - GAP) };
    }
  }
  return null;
}

function endDrag(commit) {
  if (!drag) return;
  const { id, active, candidate } = drag;
  if (active) {
    if (commit) {
      dockState.delete(id);
      if (candidate) dockState.set(id, candidate); // re-insert so a re-dock goes last in dock order
    }
    if (ghostEl) ghostEl.hidden = true;
    if (previewEl) previewEl.hidden = true;
    document.body.classList.remove('is-dragging');
    updateGrid();
  }
  drag = null;
}

tilesEl.addEventListener('pointerdown', (e) => {
  if (!e.isPrimary || e.button !== 0) return;
  if (drag) endDrag(false); // recover from a lost pointerup (released outside the window)
  const bar = e.target.closest ? e.target.closest('.tile-bar') : null;
  if (!bar) return;
  if (e.target.closest('button')) return; // close button etc. stay clickable
  const tile = bar.closest('.tile');
  if (!tile) return;
  drag = {
    id: tile.dataset.sessionId,
    tile,
    pointerId: e.pointerId,
    startX: e.clientX,
    startY: e.clientY,
    active: false,
    candidate: null,
  };
});

window.addEventListener('pointermove', (e) => {
  if (!drag || e.pointerId !== drag.pointerId) return;
  if (!drag.active) {
    const dx = e.clientX - drag.startX,
      dy = e.clientY - drag.startY;
    if (Math.hypot(dx, dy) < DRAG_THRESHOLD) return;
    drag.active = true;
    document.body.classList.add('is-dragging');
    ensureDragElements();
    ghostEl.textContent = drag.tile.querySelector('.tile-title').textContent;
    ghostEl.hidden = false;
  }
  const tilesRect = tilesEl.getBoundingClientRect();
  ghostEl.style.left = `${e.clientX - tilesRect.left}px`;
  ghostEl.style.top = `${e.clientY - tilesRect.top}px`;
  const candidate = edgeCandidate(e.clientX, e.clientY);
  drag.candidate = candidate;
  if (candidate) {
    const r = trialDockRect(drag.id, candidate);
    if (r) {
      previewEl.style.left = `${r.x}px`;
      previewEl.style.top = `${r.y}px`;
      previewEl.style.width = `${r.w}px`;
      previewEl.style.height = `${r.h}px`;
      previewEl.hidden = false;
    }
  } else {
    previewEl.hidden = true;
  }
});

window.addEventListener('pointerup', (e) => {
  if (!drag || e.pointerId !== drag.pointerId) return;
  endDrag(true);
});

window.addEventListener('pointercancel', (e) => {
  if (!drag || e.pointerId !== drag.pointerId) return;
  endDrag(false);
});

window.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && drag) {
    endDrag(false);
    return;
  }
  const isTerminal = isTerminalCombo(e);
  if (!isNavCombo(e) && !isPaneCycleCombo(e) && !isTerminal) return; // Ctrl+Alt only
  if (drag) return; // never navigate mid-drag
  if (document.querySelector('dialog[open]')) return; // modal open: let it keep the keyboard
  e.preventDefault(); // swallow combo so nothing else sees it
  e.stopPropagation();
  if (isTerminal) {
    // No-op with nothing focused or a running session missing (the button
    // behaves the same way).
    const target = activeId ? sessions.get(activeId) : null;
    if (target) openTerminalPane(target);
    return;
  }
  if (isPaneCycleCombo(e)) {
    const direction = paneCycleDirection(e);
    // The active pane lives inside the active tile; no-op with nothing focused.
    suppressMouseFocus();
    cyclePanes(sessions.get(activeId), direction);
    return;
  }
  navigateToTile(e.key);
});

async function fetchJSON(path, options) {
  const res = await fetch(path, options);
  let body = null;
  try {
    body = await res.json();
  } catch (_) {
    /* no body */
  }
  return { res, body };
}

function setConn(ok) {
  connEl.textContent = ok ? 'connected' : 'disconnected';
  connEl.classList.toggle('conn-ok', ok);
  connEl.classList.toggle('conn-bad', !ok);
}

const GAP = 8; // matches #tiles padding/gap feel; each tile is positioned within padding
const EDGE_ZONE = 48; // px from container edge that arms an edge candidate
const DRAG_THRESHOLD = 5; // px before a press becomes a drag

// Binary-space-partition inside `rect`: repeatedly split the largest-area rect
// in half along its longer axis until each rect holds one tile. Assigns cells
// to `tiles` (DOM order) in split (dwindle) order and writes them into `assign`:
// each split replaces a rect with its two halves in place, so the newest tile
// lands in the most recently created half.
function bspRect(tiles, rect, assign) {
  const n = tiles.length;
  if (n === 0) return;
  if (n === 1) {
    assign.set(tiles[0], { x: rect.x, y: rect.y, w: rect.w, h: rect.h });
    return;
  }
  // Start with one rectangle, then repeatedly split the rectangle
  // with the largest area in half along its longer axis until each rect holds one tile.
  let rects = [{ x: rect.x, y: rect.y, w: rect.w, h: rect.h }];
  while (rects.length < n) {
    // pick largest-area rect to split
    let idx = 0,
      best = -1;
    for (let i = 0; i < rects.length; i++) {
      const a = rects[i].w * rects[i].h;
      if (a > best) {
        best = a;
        idx = i;
      }
    }
    const r = rects[idx];
    let first, second;
    if (r.w >= r.h) {
      const half = r.w / 2;
      first = { x: r.x, y: r.y, w: half, h: r.h };
      second = { x: r.x + half, y: r.y, w: r.w - half, h: r.h };
    } else {
      const half = r.h / 2;
      first = { x: r.x, y: r.y, w: r.w, h: half };
      second = { x: r.x, y: r.y + half, w: r.w, h: r.h - half };
    }
    rects.splice(idx, 1, first, second);
  }
  for (let i = 0; i < n; i++) {
    assign.set(tiles[i], rects[i]);
  }
}

// Compute the outer cell rect for every tile given the dock map.
// The usable area is divided into equal slots along each axis: every docked
// edge gets one slot (top / bottom / left / right) and the rest of the axis
// (or the whole axis when no such edge is docked) is one more slot. A slot
// with no tiles collapses. Undocked tiles BSP-tile the center slot; docked
// strips split their slot evenly along the stack axis. The usable area is
// always fully covered; no client-area space is left empty.
// Returns Map(tile -> {x, y, w, h}).
function computeAssignments(tiles, docks) {
  const assign = new Map();
  const u = {
    x: GAP,
    y: GAP,
    w: Math.max(0, tilesEl.clientWidth - 2 * GAP),
    h: Math.max(0, tilesEl.clientHeight - 2 * GAP),
  };
  const left = [],
    right = [],
    top = [],
    bottom = [],
    undocked = [];
  for (const tile of tiles) {
    const edge = docks.get(tile.dataset.sessionId);
    if (edge === 'left') left.push(tile);
    else if (edge === 'right') right.push(tile);
    else if (edge === 'top') top.push(tile);
    else if (edge === 'bottom') bottom.push(tile);
    else undocked.push(tile);
  }
  const rows =
    (top.length ? 1 : 0) + (bottom.length ? 1 : 0) + (undocked.length || left.length || right.length ? 1 : 0);
  const rowH = rows ? u.h / rows : 0;
  const topH = top.length ? rowH : 0;
  const bottomH = bottom.length ? rowH : 0;
  const bandY = u.y + topH;
  const bandH = Math.max(0, u.h - topH - bottomH);
  const cols = (left.length ? 1 : 0) + (right.length ? 1 : 0) + (undocked.length ? 1 : 0);
  const colW = cols ? u.w / cols : 0;
  const leftW = left.length ? colW : 0;
  const rightW = right.length ? colW : 0;
  const rightX = u.x + u.w - rightW;
  // Split each strip evenly along its stack axis; gaps come from placement insets.
  if (top.length) {
    const cellW = u.w / top.length;
    top.forEach((tile, i) => assign.set(tile, { x: u.x + i * cellW, y: u.y, w: cellW, h: topH }));
  }
  if (bottom.length) {
    const cellW = u.w / bottom.length;
    bottom.forEach((tile, i) => assign.set(tile, { x: u.x + i * cellW, y: u.y + u.h - bottomH, w: cellW, h: bottomH }));
  }
  if (left.length) {
    const cellH = bandH / left.length;
    left.forEach((tile, i) => assign.set(tile, { x: u.x, y: bandY + i * cellH, w: leftW, h: cellH }));
  }
  if (right.length) {
    const cellH = bandH / right.length;
    right.forEach((tile, i) => assign.set(tile, { x: rightX, y: bandY + i * cellH, w: rightW, h: cellH }));
  }
  // Remainder for the BSP layout of undocked tiles.
  const remainder = { x: u.x + leftW, y: bandY, w: Math.max(0, u.w - leftW - rightW), h: bandH };
  if (undocked.length) bspRect(undocked, remainder, assign);
  return assign;
}

function layout() {
  const tiles = [...tilesEl.querySelectorAll('.tile')];
  const map = computeAssignments(tiles, dockState);
  for (const [tile, r] of map) {
    place(tile, r.x + GAP / 2, r.y + GAP / 2, Math.max(0, r.w - GAP), Math.max(0, r.h - GAP));
  }
  for (const [, entry] of sessions) layoutTilePanes(entry);
}

function place(tile, x, y, w, h) {
  tile.style.left = `${x}px`;
  tile.style.top = `${y}px`;
  tile.style.width = `${w}px`;
  tile.style.height = `${h}px`;
}

function updateGrid() {
  layout();
}

window.addEventListener('resize', () => layout());

/* ---------- health / connection indicator ---------- */

async function pollHealth() {
  try {
    const { res } = await fetchJSON('/api/health');
    setConn(res.ok);
  } catch (_) {
    setConn(false);
  }
}
setInterval(pollHealth, 5000);

/* ---------- new session dialog ---------- */

let configTimer = null;
let configOk = false;
let configSeq = 0;

const VOLUME_PATH_RE = /^(\/|~\/)[^:\x00-\x1f]*$/;

const TRASH_ICON =
  '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 6h18"/><path d="M8 6V4a1 1 0 0 1 1-1h6a1 1 0 0 1 1 1v2"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6"/><path d="M14 11v6"/></svg>';

function makeTrashButton(label) {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'icon-btn volume-remove';
  button.title = label;
  button.setAttribute('aria-label', label);
  button.innerHTML = TRASH_ICON;
  return button;
}

// Shared volume rows for the new-session and prompt dialogs: a typed path
// input, a read-only checkbox (appends ":ro") and a trashcan removal button.
// The native picker flow (+ button and Folder…/File… menu) is optional.
function setupVolumeList({ list, error, addButton, menu }) {
  const rows = () => [...list.querySelectorAll('.list-row')];

  function entries() {
    const result = [];
    for (const row of rows()) {
      const path = row.querySelector('.volume-path').value.trim();
      if (!path) continue;
      const readOnly = row.querySelector('.volume-readonly').checked;
      result.push(readOnly ? `${path}:ro` : path);
    }
    return result;
  }

  function refresh() {
    // Mirror utils.validate_volumes: same path is only an error with
    // conflicting flags; exact duplicates are deduped at launch.
    const seen = new Map();
    const problems = [];
    for (const row of rows()) {
      const path = row.querySelector('.volume-path').value.trim();
      if (!path) continue;
      if (!VOLUME_PATH_RE.test(path)) {
        problems.push(`invalid path: ${path}`);
        continue;
      }
      const flag = row.querySelector('.volume-readonly').checked ? 'ro' : '';
      if (seen.has(path) && seen.get(path) !== flag) {
        problems.push(`conflicting read-only flags for ${path}`);
      } else {
        seen.set(path, flag);
      }
    }
    error.textContent = problems.join('; ');
    return problems.length === 0;
  }

  function addRow(path) {
    const row = document.createElement('div');
    row.className = 'list-row volume-row';
    const input = document.createElement('input');
    input.type = 'text';
    input.className = 'volume-path';
    input.placeholder = '/path or ~/path';
    input.autocomplete = 'off';
    input.spellcheck = false;
    input.value = path || '';
    input.addEventListener('input', refresh);
    const roLabel = document.createElement('label');
    roLabel.className = 'checkbox-row volume-readonly-label';
    const ro = document.createElement('input');
    ro.type = 'checkbox';
    ro.className = 'volume-readonly';
    roLabel.append(ro, Object.assign(document.createElement('span'), { textContent: 'read only' }));
    const remove = makeTrashButton('Remove volume');
    remove.addEventListener('click', () => {
      row.remove();
      refresh();
    });
    row.append(input, roLabel, remove);
    list.append(row);
    return input;
  }

  function clear() {
    list.textContent = '';
    error.textContent = '';
  }

  if (addButton && menu) {
    const toggleAddMenu = (open) => {
      const show = open === undefined ? menu.hidden : open;
      menu.hidden = !show;
      addButton.setAttribute('aria-expanded', String(show));
    };

    async function pick(kind) {
      toggleAddMenu(false);
      addButton.disabled = true;
      try {
        const { res, body } = await fetchJSON(kind === 'file' ? '/api/pick-file' : '/api/pick-directory', {
          method: 'POST',
        });
        if (!res.ok) {
          error.textContent = (body && body.error) || `${kind} picker unavailable (${res.status})`;
          return;
        }
        if (body && body.cancelled) return;
        if (body && body.path) {
          const input = addRow(body.path);
          input.focus();
        }
        refresh();
      } catch (err) {
        error.textContent = `${kind} picker failed: ${err}`;
      } finally {
        addButton.disabled = false;
      }
    }

    addButton.addEventListener('click', () => toggleAddMenu());
    menu.addEventListener('click', (ev) => {
      const item = ev.target.closest('[data-kind]');
      if (item) pick(item.dataset.kind);
    });
    document.addEventListener('click', (ev) => {
      if (!menu.hidden && !menu.contains(ev.target) && ev.target !== addButton) {
        toggleAddMenu(false);
      }
    });
    document.addEventListener('keydown', (ev) => {
      if (ev.key === 'Escape' && !menu.hidden) toggleAddMenu(false);
    });
  }

  return { entries, refresh, addRow, clear };
}

const sessionVolumes = setupVolumeList(nsVolumeEls);
const promptVolumes = setupVolumeList(pdVolumeEls);

function populateAgents(body) {
  agentSelect.innerHTML = '';
  for (const agent of body.valid_agents || []) {
    const opt = document.createElement('option');
    opt.value = agent;
    opt.textContent = agent;
    if (agent === body.default_agent) opt.selected = true;
    agentSelect.appendChild(opt);
  }
  agentSelect.disabled = false;
}

// Prefill the sandbox checkbox with the effective configuration the server
// reports for this project, so the checked state matches the boundary the
// session would get from configuration alone.
function prefillSandbox(body) {
  if (typeof body.sandbox_enabled === 'boolean') sandboxInput.checked = body.sandbox_enabled;
}

function resetDialog() {
  projectInput.value = '';
  nameInput.value = '';
  sandboxInput.checked = true;
  sandboxInput.disabled = false;
  resetInput.checked = false;
  resetInput.disabled = false;
  agentSelect.innerHTML = '';
  agentSelect.disabled = true;
  configBox.textContent = 'Enter a project path to detect configuration.';
  configBox.classList.remove('error');
  configOk = false;
  startBtn.disabled = true;
  projectConfigBtn.disabled = true;
  projectConfigNote.textContent = '';
  sessionVolumes.clear();
}

function showConfigError(msg) {
  configBox.textContent = msg;
  configBox.classList.add('error');
  agentSelect.innerHTML = '';
  agentSelect.disabled = true;
  configOk = false;
  startBtn.disabled = true;
  projectConfigBtn.disabled = true;
  projectConfigNote.textContent = '';
}

async function loadConfig() {
  const project = projectInput.value.trim();
  if (!project) {
    configOk = false;
    startBtn.disabled = true;
    projectConfigBtn.disabled = true;
    projectConfigNote.textContent = '';
    configBox.classList.remove('error');
    configBox.textContent = 'Enter a project path to detect configuration.';
    await loadDefaultAgent();
    return;
  }
  const seq = ++configSeq;
  try {
    const { res, body } = await fetchJSON(`/api/config?project=${encodeURIComponent(project)}`);
    if (seq !== configSeq) return; // stale response; a newer lookup is in flight
    if (!res.ok) {
      showConfigError((body && body.error) || `config lookup failed (${res.status})`);
      return;
    }
    configBox.classList.remove('error');
    configBox.textContent =
      `Default agent: ${body.default_agent}\n` +
      `agent.mode: ${body.agent_mode}\n` +
      `sandbox: ${body.sandbox_enabled ? 'enabled' : 'disabled'}\n` +
      `wtmcp: ${body.wtmcp_enabled ? 'enabled' : 'disabled'}`;
    populateAgents(body);
    prefillSandbox(body);
    configOk = true;
    startBtn.disabled = false;
    projectConfigBtn.disabled = false;
    projectConfigNote.textContent = 'Writes .arkai.yaml in the project';
  } catch (err) {
    if (seq !== configSeq) return;
    showConfigError(`config lookup failed: ${err}`);
  }
}

// Populate the dropdown from the user configuration before a project path is
// entered, so it is never empty; the same defaults re-apply once a project is
// entered and override them.
async function loadDefaultAgent() {
  const seq = ++configSeq;
  try {
    const { res, body } = await fetchJSON('/api/config');
    if (seq !== configSeq) return;
    if (!res.ok) throw new Error((body && body.error) || `status ${res.status}`);
    populateAgents(body);
    prefillSandbox(body);
  } catch (_) {
    // Fall back to the supported agents so the dropdown is never empty.
    if (seq !== configSeq) return;
    populateAgents({
      valid_agents: ['claude', 'codex', 'crush', 'omp', 'opencode', 'pi'],
      default_agent: 'opencode',
    });
  }
}

async function forgetCachedCredentials(button) {
  if (button) button.disabled = true;
  try {
    const { res, body } = await fetchJSON('/api/credentials/forget', { method: 'POST' });
    if (!res.ok) {
      showToast((body && body.error) || `forget failed (${res.status})`, { type: 'error' });
      return;
    }
    showToast(`Forgot ${(body && body.cleared) || 0} cached credential(s)`);
  } catch (err) {
    showToast(`forget failed: ${err}`, { type: 'error' });
  } finally {
    if (button) button.disabled = false;
  }
}

browseBtn.addEventListener('click', async () => {
  browseBtn.disabled = true;
  try {
    const { res, body } = await fetchJSON('/api/pick-directory', { method: 'POST' });
    if (!res.ok) {
      showConfigError((body && body.error) || `folder picker unavailable (${res.status})`);
      return;
    }
    if (body && body.cancelled) return;
    if (body && body.path) {
      projectInput.value = body.path;
      clearTimeout(configTimer);
      loadConfig();
    }
  } catch (err) {
    showConfigError(`folder picker failed: ${err}`);
  } finally {
    browseBtn.disabled = false;
  }
});

projectInput.addEventListener('input', () => {
  clearTimeout(configTimer);
  configTimer = setTimeout(loadConfig, 250);
});

newBtn.addEventListener('click', () => {
  resetDialog();
  dialog.showModal();
  projectInput.focus();
  loadDefaultAgent();
});
cancelBtn.addEventListener('click', () => dialog.close());
nameInput.addEventListener('input', () => {
  const hasName = !!nameInput.value.trim();
  resetInput.disabled = hasName;
  if (hasName) resetInput.checked = false;
});

form.addEventListener('submit', async (ev) => {
  ev.preventDefault();
  if (!configOk) return;
  if (!currentWorkspaceToken) {
    showToast('Workspace is not ready yet; try again in a moment', { type: 'error' });
    return;
  }
  if (!sessionVolumes.refresh()) {
    nsVolumeEls.error.scrollIntoView({ block: 'nearest' });
    return;
  }
  startBtn.disabled = true;
  const project = projectInput.value.trim();
  const agent = agentSelect.value;
  const name = nameInput.value.trim();
  const volumes = sessionVolumes.entries();
  // Build and lay out the tile first so the agent's PTY is born with the
  // fitted size instead of a server-side default it has to correct later.
  const prepared = prepareTile(project, agent, name);
  try {
    const payload = {
      project,
      agent,
      name,
      theme: resolveTheme(getThemeMode()),
      workspace: currentWorkspaceToken,
      sandbox: sandboxInput.checked,
    };
    if (volumes.length) payload.volumes = volumes;
    if (resetInput.checked && !name) payload.reset_session = true;
    if (prepared.cols !== null && prepared.rows !== null) {
      payload.cols = prepared.cols;
      payload.rows = prepared.rows;
    }
    const { res, body } = await fetchJSON('/api/sessions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      prepared.dispose();
      showConfigError((body && body.error) || `failed to start session (${res.status})`);
      startBtn.disabled = false;
      return;
    }
    dialog.close();
    createTile({ ...body, _prepared: prepared });
  } catch (err) {
    prepared.dispose();
    showConfigError(`failed to start session: ${err}`);
    startBtn.disabled = false;
  }
});

/* ---------- prompt runs ---------- */

const newPromptBtn = document.getElementById('new-prompt-btn');
const promptRunsEl = document.getElementById('prompt-runs');
const promptDialog = document.getElementById('prompt-dialog');
const promptForm = document.getElementById('prompt-form');
const pdName = document.getElementById('pd-name');
const pdAgent = document.getElementById('pd-agent');
const pdModel = document.getElementById('pd-model');
const pdPrompt = document.getElementById('pd-prompt');
const pdCwd = document.getElementById('pd-cwd');
const pdBrowse = document.getElementById('pd-browse');
const pdDefaultHint = document.getElementById('pd-default-hint');
const pdFormError = document.getElementById('prompt-form-error');
const pdCancel = document.getElementById('pd-cancel');
const pdRunBtn = document.getElementById('pd-run');
const promptCreateView = document.getElementById('prompt-create-view');
const promptOutputView = document.getElementById('prompt-output-view');
const pdRunTitle = document.getElementById('pd-run-title');
const pdRunPill = document.getElementById('pd-run-pill');
const pdTerm = document.getElementById('pd-term');
const pdResult = document.getElementById('pd-result');
const pdCopy = document.getElementById('pd-copy');
const pdDismiss = document.getElementById('pd-dismiss');
const pdClose = document.getElementById('pd-close');
const pdOutputTabs = document.getElementById('pd-output-tabs');
const pdTabAnswer = document.getElementById('pd-tab-answer');
const pdTabPrompt = document.getElementById('pd-tab-prompt');
const pdAnswerPanel = document.getElementById('pd-answer-panel');
const pdPromptPanel = document.getElementById('pd-prompt-panel');
const pdPromptText = document.getElementById('pd-prompt-text');

// Switch between the Answer (result/terminal) and Prompt (request) tabs.
function setPromptOutputTab(tab) {
  const answer = tab === 'answer';
  pdTabAnswer.classList.toggle('active', answer);
  pdTabPrompt.classList.toggle('active', !answer);
  pdTabAnswer.setAttribute('aria-selected', String(answer));
  pdTabPrompt.setAttribute('aria-selected', String(!answer));
  pdAnswerPanel.hidden = !answer;
  pdPromptPanel.hidden = answer;
}

const promptRuns = new Map(); // id -> { id, name, status, button, label }
const promptTexts = new Map(); // id -> requested prompt (this page session only; server omits it)
const promptWatchers = new Map(); // id -> EventSource watching for exit (toast feedback)
let promptRunSeq = 0;
let promptDialogRunId = null; // id of the run shown in the output view, if any
let promptTerm = null; // xterm shown while a run is in flight
let promptFitAddon = null;
let promptEventSource = null; // SSE attached to the open output dialog
let currentResultText = '';

function promptRunLabel(run) {
  if (run.name) return run.name;
  const seq = ++promptRunSeq;
  return `Prompt ${seq}`;
}

function makePromptRunButton(run, label) {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = `prompt-run-btn prompt-run-${run.status}`;
  btn.innerHTML = '<span class="prompt-run-dot"></span><span class="prompt-run-label"></span>';
  btn.querySelector('.prompt-run-label').textContent = label;
  btn.title = `${label} — ${run.status}`;
  btn.addEventListener('click', () => openPromptOutput(run.id));
  return btn;
}

function renderPromptRunButton(run) {
  if (promptRuns.has(run.id)) return promptRuns.get(run.id);
  const label = promptRunLabel(run);
  const button = makePromptRunButton(run, label);
  const entry = { id: run.id, name: run.name, status: run.status, button, label };
  promptRuns.set(run.id, entry);
  promptRunsEl.appendChild(button);
  if (run.status === 'running') watchPromptRun(entry);
  return entry;
}

function setPromptRunStatus(id, status) {
  const entry = promptRuns.get(id);
  if (!entry) return;
  entry.status = status;
  entry.button.className = `prompt-run-btn prompt-run-${status}`;
  entry.button.title = `${entry.label} — ${status}`;
  if (promptDialogRunId === id) {
    pdRunPill.textContent = status;
    pdRunPill.className = `pill pill-${status}`;
  }
}

function removePromptRunButton(id) {
  const entry = promptRuns.get(id);
  if (entry) entry.button.remove();
  promptRuns.delete(id);
  promptTexts.delete(id);
  const watcher = promptWatchers.get(id);
  if (watcher) {
    watcher.close();
    promptWatchers.delete(id);
  }
}

function watchPromptRun(entry) {
  if (promptWatchers.has(entry.id)) return;
  const es = new EventSource(`/api/prompts/${entry.id}/events`);
  promptWatchers.set(entry.id, es);
  es.addEventListener('exit', (e) => {
    let code = null;
    try {
      code = JSON.parse(e.data).code;
    } catch (_) {
      /* ignore */
    }
    es.close();
    promptWatchers.delete(entry.id);
    const status = code === 0 ? 'done' : 'error';
    setPromptRunStatus(entry.id, status);
    // Dismiss already removed the button and toasted; don't double-report.
    if (!promptRuns.has(entry.id)) return;
    showToast(
      status === 'done' ? `Prompt '${entry.label}' finished` : `Prompt '${entry.label}' failed`,
      status === 'done' ? undefined : { type: 'error' },
    );
  });
  es.onerror = () => {
    /* keepalive lapses are non-fatal; exit event drives state */
  };
}

function resetPromptForm() {
  pdName.value = '';
  pdModel.value = '';
  pdPrompt.value = '';
  pdCwd.value = '';
  promptVolumes.clear();
  pdFormError.hidden = true;
  pdFormError.textContent = '';
  delete pdFormError.dataset.kind;
  pdRunBtn.disabled = false;
  const def = promptForm.querySelector('input[name="pd-target"][value="default"]');
  if (def) def.checked = true;
}

function showPromptCreateView() {
  promptCreateView.hidden = false;
  promptOutputView.hidden = true;
  promptDialogRunId = null;
}

function showPromptOutputView() {
  promptCreateView.hidden = true;
  promptOutputView.hidden = false;
}

function showPromptFormError(msg) {
  pdFormError.textContent = msg;
  pdFormError.hidden = false;
  pdFormError.dataset.kind = 'form';
}

let promptConfigTimer = null;
let promptConfigSeq = 0;
let promptConfigOk = true; // no CWD: server config is always usable

function promptConfigError(msg) {
  pdAgent.innerHTML = '';
  showPromptFormError(msg);
  pdFormError.dataset.kind = 'config';
  promptConfigOk = false;
  pdRunBtn.disabled = true;
}

async function fetchPromptConfig() {
  const cwd = pdCwd.value.trim();
  if (!cwd) {
    await fetchPromptConfigDefault();
    return;
  }
  const seq = ++promptConfigSeq;
  promptConfigOk = false;
  pdRunBtn.disabled = true;
  try {
    const { res, body } = await fetchJSON(`/api/prompt-config?project=${encodeURIComponent(cwd)}`);
    if (seq !== promptConfigSeq) return; // stale response; a newer lookup is in flight
    if (!res.ok) {
      promptConfigError((body && body.error) || `config lookup failed (${res.status})`);
      pdDefaultHint.textContent = 'unavailable';
      return;
    }
    applyPromptConfig(body);
  } catch (err) {
    if (seq !== promptConfigSeq) return;
    promptConfigError(`config lookup failed: ${err}`);
    pdDefaultHint.textContent = 'unavailable';
  }
}

// No CWD: load the server's config without a project path (server cwd).
async function fetchPromptConfigDefault() {
  const seq = ++promptConfigSeq;
  try {
    const { res, body } = await fetchJSON('/api/prompt-config');
    if (seq !== promptConfigSeq) return;
    if (!res.ok) throw new Error((body && body.error) || `status ${res.status}`);
    applyPromptConfig(body);
  } catch (_) {
    if (seq !== promptConfigSeq) return;
    pdAgent.innerHTML = '';
    const opt = document.createElement('option');
    opt.value = 'opencode';
    opt.textContent = 'opencode';
    pdAgent.appendChild(opt);
    pdDefaultHint.textContent = 'unavailable';
    showPromptFormError('Could not load agents — check connection.');
    pdFormError.dataset.kind = 'config';
    // Fallback agent is still usable: the server validates agent on submit.
    promptConfigOk = true;
    pdRunBtn.disabled = false;
  }
}

function applyPromptConfig(body) {
  pdAgent.innerHTML = '';
  for (const agent of body.valid_agents || []) {
    const opt = document.createElement('option');
    opt.value = agent;
    opt.textContent = agent;
    if (agent === body.default_agent) opt.selected = true;
    pdAgent.appendChild(opt);
  }
  const mode = body.agent_mode || 'local';
  let hint = `agent.mode: ${mode}`;
  if (mode === 'cloud') hint += `, cloud default: ${body.cloud_default || 'none'}`;
  pdDefaultHint.textContent = hint;
  if (pdFormError.dataset.kind === 'config') {
    pdFormError.hidden = true;
    pdFormError.textContent = '';
    delete pdFormError.dataset.kind;
  }
  promptConfigOk = true;
  pdRunBtn.disabled = false;
}

newPromptBtn.addEventListener('click', () => {
  resetPromptForm();
  showPromptCreateView();
  promptDialog.showModal();
  pdPrompt.focus();
  fetchPromptConfigDefault();
});

pdBrowse.addEventListener('click', async () => {
  pdBrowse.disabled = true;
  try {
    const { res, body } = await fetchJSON('/api/pick-directory', { method: 'POST' });
    if (!res.ok) {
      showPromptFormError((body && body.error) || `folder picker unavailable (${res.status})`);
      return;
    }
    if (body && body.cancelled) return;
    if (body && body.path) {
      pdCwd.value = body.path;
      clearTimeout(promptConfigTimer);
      fetchPromptConfig();
    }
  } catch (err) {
    showPromptFormError(`folder picker failed: ${err}`);
  } finally {
    pdBrowse.disabled = false;
  }
});

pdCwd.addEventListener('input', () => {
  clearTimeout(promptConfigTimer);
  promptConfigTimer = setTimeout(fetchPromptConfig, 250);
});

pdCancel.addEventListener('click', () => promptDialog.close());

promptForm.addEventListener('submit', async (ev) => {
  ev.preventDefault();
  const prompt = pdPrompt.value.trim();
  if (!prompt) {
    showPromptFormError('Enter a prompt');
    return;
  }
  if (!promptConfigOk) return;
  if (!promptVolumes.refresh()) {
    pdVolumeEls.error.scrollIntoView({ block: 'nearest' });
    return;
  }
  pdRunBtn.disabled = true;
  pdFormError.hidden = true;
  pdFormError.textContent = '';
  delete pdFormError.dataset.kind;
  const checked = promptForm.querySelector('input[name="pd-target"]:checked');
  const rawTarget = checked ? checked.value : 'default';
  const cwd = pdCwd.value.trim();
  const volumes = promptVolumes.entries();
  const payload = {
    name: pdName.value.trim(),
    agent: pdAgent.value,
    model: pdModel.value.trim() || null,
    prompt,
  };
  if (cwd) payload.cwd = cwd;
  if (volumes.length) payload.volumes = volumes;
  if (rawTarget === 'default' || rawTarget === 'local') {
    payload.target = rawTarget;
  } else if (rawTarget.startsWith('cloud:')) {
    payload.target = 'cloud';
    payload.cloud_service = rawTarget.slice('cloud:'.length);
  } else {
    payload.target = 'default';
  }
  try {
    const { res, body } = await fetchJSON('/api/prompts', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      showPromptFormError((body && body.error) || `failed to start prompt (${res.status})`);
      pdRunBtn.disabled = false;
      return;
    }
    if (body && body.id) promptTexts.set(body.id, prompt);
    promptDialog.close();
    renderPromptRunButton(body);
  } catch (err) {
    showPromptFormError(`failed to start prompt: ${err}`);
    pdRunBtn.disabled = false;
  }
});

function disposePromptTerm() {
  if (promptEventSource) {
    promptEventSource.close();
    promptEventSource = null;
  }
  if (promptTerm) {
    try {
      promptTerm.dispose();
    } catch (_) {
      /* already gone */
    }
    promptTerm = null;
  }
  promptFitAddon = null;
  pdTerm.innerHTML = '';
}

function renderPromptResult(detail) {
  disposePromptTerm();
  pdTerm.hidden = true;
  pdResult.hidden = false;
  let text;
  if (detail.status === 'done') text = detail.answer || '(empty answer)';
  else if (detail.status === 'error') text = detail.error || 'Prompt failed.';
  else if (detail.status === 'closed') {
    text =
      (detail.output && `Stopped before finishing. Output so far:\n\n${detail.output}`) || 'Stopped before finishing.';
  } else text = '';
  setMarkdown(pdResult, text);
  pdResult.classList.toggle('plain-text', !md);
  currentResultText = text;
  pdCopy.disabled = false;
  pdCopy.textContent = 'Copy to clipboard';
  pdRunPill.textContent = detail.status;
  pdRunPill.className = `pill pill-${detail.status}`;
}

async function loadPromptResult(id) {
  const { res, body } = await fetchJSON(`/api/prompts/${id}`);
  if (!res.ok) {
    showToast((body && body.error) || `run not available (${res.status})`, { type: 'error' });
    return;
  }
  renderPromptResult(body);
}

async function openPromptOutput(id) {
  disposePromptTerm();
  showPromptOutputView();
  promptDialogRunId = id;
  const storedPrompt = promptTexts.get(id);
  const promptAvailable = promptTexts.has(id);
  setMarkdown(
    pdPromptText,
    promptAvailable
      ? storedPrompt
      : '*Prompt text is not available for runs restored from before this page was loaded.*',
  );
  pdPromptText.classList.toggle('plain-text', !md);
  setPromptOutputTab('answer');
  pdCopy.disabled = true;
  pdResult.hidden = true;
  pdTerm.hidden = false;
  pdTerm.innerHTML = '';
  pdRunTitle.textContent = '';
  pdRunPill.textContent = 'running';
  pdRunPill.className = 'pill pill-running';
  let detail = null;
  try {
    const { res, body } = await fetchJSON(`/api/prompts/${id}`);
    if (res.status === 404 || (!res.ok && !body)) {
      // In-memory registry lost the run (e.g. server restarted); drop the stale button.
      removePromptRunButton(id);
      promptDialogRunId = null;
      promptDialog.close();
      showToast((body && body.error) || 'unknown prompt run', { type: 'error' });
      return;
    }
    if (res.ok) detail = body;
  } catch (err) {
    promptDialogRunId = null;
    showToast(`failed to load run: ${err}`, { type: 'error' });
    return;
  }
  if (!detail) {
    promptDialogRunId = null;
    showToast('failed to load run', { type: 'error' });
    return;
  }
  const entry = promptRuns.get(id);
  pdRunTitle.textContent = entry ? entry.label : detail.name || 'Prompt';
  pdRunTitle.title = pdRunTitle.textContent;
  pdRunPill.textContent = detail.status;
  pdRunPill.className = `pill pill-${detail.status}`;
  if (detail.status !== 'running') {
    renderPromptResult(detail);
    promptDialog.showModal();
    return;
  }
  pdCopy.disabled = true;
  promptDialog.showModal();
  // xterm must be created after the dialog is laid out, then fitted.
  promptTerm = new Terminal({
    fontSize: 12,
    cursorBlink: false,
    disableStdin: true,
    theme: XTERM_THEMES[resolveTheme(getThemeMode())],
  });
  promptFitAddon = new FitAddon.FitAddon();
  promptTerm.loadAddon(promptFitAddon);
  promptTerm.open(pdTerm);
  requestAnimationFrame(() => {
    try {
      promptFitAddon.fit();
    } catch (_) {
      /* not laid out yet */
    }
  });
  const es = new EventSource(`/api/prompts/${id}/events`);
  promptEventSource = es;
  es.addEventListener('output', (e) => {
    try {
      promptTerm.write(JSON.parse(e.data).data);
    } catch (_) {
      /* ignore malformed frame */
    }
  });
  es.addEventListener('exit', () => {
    es.close();
    promptEventSource = null;
    disposePromptTerm();
    loadPromptResult(id);
  });
  es.onerror = () => {
    const entryNow = promptRuns.get(id);
    if (entryNow && entryNow.status === 'running') setConn(false);
  };
}

pdOutputTabs.addEventListener('click', (ev) => {
  const btn = ev.target.closest ? ev.target.closest('.prompt-tab') : null;
  if (!btn || !btn.dataset.tab) return;
  setPromptOutputTab(btn.dataset.tab);
});
pdClose.addEventListener('click', () => promptDialog.close());
promptDialog.addEventListener('close', () => {
  disposePromptTerm();
  promptDialogRunId = null;
});

pdCopy.addEventListener('click', async () => {
  const text = currentResultText;
  const markCopied = () => {
    pdCopy.textContent = 'Copied ✓';
    setTimeout(() => {
      pdCopy.textContent = 'Copy to clipboard';
    }, 2000);
  };
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(text);
      markCopied();
      return;
    }
    throw new Error('clipboard API unavailable');
  } catch (_) {
    // Fallback for non-secure contexts: hidden textarea + execCommand.
    try {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.setAttribute('readonly', '');
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand('copy');
      ta.remove();
      if (ok) {
        markCopied();
        return;
      }
      throw new Error('execCommand rejected');
    } catch (_2) {
      showToast('copy failed — select the text and copy manually', { type: 'error' });
    }
  }
});

pdDismiss.addEventListener('click', async () => {
  const id = promptDialogRunId;
  if (!id) {
    promptDialog.close();
    return;
  }
  const entry = promptRuns.get(id);
  const label = entry ? entry.label : 'this prompt';
  if (entry && entry.status === 'running') {
    if (!confirm(`Stop the running prompt '${label}'?`)) return;
  }
  try {
    await fetch(`/api/prompts/${id}/close`, { method: 'POST' });
  } catch (_) {
    /* server unreachable — button is removed regardless */
  }
  removePromptRunButton(id);
  promptDialog.close();
  showToast(`Prompt '${label}' dismissed`);
});

async function restorePromptRuns() {
  try {
    const { res, body } = await fetchJSON('/api/prompts');
    if (!res.ok) return;
    for (const run of body.runs || []) renderPromptRunButton(run);
  } catch (_) {
    /* ignore */
  }
}

/* ---------- tiles ---------- */

function basename(p) {
  const parts = String(p).split('/').filter(Boolean);
  return parts.length ? parts[parts.length - 1] : p;
}

// Tear down one pane: close its event source, ResizeObservers and xterm.
function disposePane(pane) {
  if (pane.resizeObserver) pane.resizeObserver.disconnect();
  if (pane.windowResize) window.removeEventListener('resize', pane.windowResize);
  if (pane.eventSource) {
    try {
      pane.eventSource.close();
    } catch (_) {
      /* already closed */
    }
  }
  if (pane.term) {
    try {
      pane.term.dispose();
    } catch (_) {
      /* already disposed */
    }
  }
  pane.el.remove();
}

function disposeTile(entry) {
  for (const pane of [...entry.panes]) disposePane(pane);
  entry.panes = [];
  entry.activePane = null;
  dockState.delete(entry.tile.dataset.sessionId);
  sessions.delete(entry.tile.dataset.sessionId);
  entry.tile.remove();
  if (activeId === entry.tile.dataset.sessionId) {
    activeId = null;
    const next = sessions.keys().next().value;
    if (next !== undefined) setActive(next);
  }
  updateGrid();
}

// Lay out a tile's panes scoped to the tile body (absolute-positioned,
// insertion order = DOM order). The agent pane carries the highest weight:
// with k terminals it gets 1/2^ceil(k/2) of the body (halved every other
// terminal), and the terminals divide the remainder with the same recursive
// BSP as the workspace — so a first terminal halves the agent, the second
// halves the terminals, the third halves the agent again. Splits follow the
// longer axis of each region.
function layoutTilePanes(entry) {
  const body = entry.tile.querySelector('.tile-body');
  const panes = entry.panes.map((p) => p.el);
  if (!panes.length) return;
  // Mirrors #tiles geometry: an inner padding of PANE_GAP around the area.
  const rect = {
    x: PANE_GAP,
    y: PANE_GAP,
    w: Math.max(0, body.clientWidth - 2 * PANE_GAP),
    h: Math.max(0, body.clientHeight - 2 * PANE_GAP),
  };
  const assign = new Map();
  const agent = entry.panes.find((p) => p.kind === 'agent');
  const terminals = entry.panes.filter((p) => p.kind === 'terminal');
  if (agent && terminals.length) {
    const k = terminals.length;
    const agentFrac = 1 / Math.pow(2, Math.ceil(k / 2));
    const vertical = rect.w >= rect.h;
    const agentSpan = (vertical ? rect.w : rect.h) * agentFrac;
    assign.set(
      agent.el,
      vertical ? { x: rect.x, y: rect.y, w: agentSpan, h: rect.h } : { x: rect.x, y: rect.y, w: rect.w, h: agentSpan },
    );
    const terminalRect = vertical
      ? { x: rect.x + agentSpan, y: rect.y, w: rect.w - agentSpan, h: rect.h }
      : { x: rect.x, y: rect.y + agentSpan, w: rect.w, h: rect.h - agentSpan };
    bspRect(
      terminals.map((p) => p.el),
      terminalRect,
      assign,
    );
  } else {
    bspRect(panes, rect, assign);
  }
  for (const [el, r] of assign) {
    el.style.left = `${r.x + PANE_GAP / 2}px`;
    el.style.top = `${r.y + PANE_GAP / 2}px`;
    el.style.width = `${Math.max(0, r.w - PANE_GAP)}px`;
    el.style.height = `${Math.max(0, r.h - PANE_GAP)}px`;
  }
  for (const pane of entry.panes) {
    if (pane.fitAddon) {
      try {
        pane.fitAddon.fit();
      } catch (_) {
        /* not laid out yet */
      }
    }
  }
  refreshPaneActive(entry);
}

// Only show the inner active-pane outline when the tile is actually split.
function refreshPaneActive(entry) {
  const split = entry.panes.length > 1;
  for (const p of entry.panes) p.el.classList.toggle('active', split && p === entry.activePane);
}

function setActivePane(entry, pane) {
  if (!entry || !pane || !entry.panes.includes(pane)) return;
  entry.activePane = pane;
  refreshPaneActive(entry);
  if (pane.term) {
    try {
      pane.term.focus();
    } catch (_) {
      /* disposed */
    }
  }
  syncEscapeLock();
}
// Move the tile's focus to the next (]) or previous ([) pane in DOM order,
// wrapping at the ends. No-op when the tile holds a single pane.
function cyclePanes(entry, direction) {
  const panes = entry && entry.panes;
  if (!panes || panes.length < 2) return;
  const current =
    entry.activePane && panes.includes(entry.activePane)
      ? panes.indexOf(entry.activePane)
      : direction > 0
        ? -1
        : panes.length; // unknown start: next cycle selects the first/last pane
  const next = (current + direction + panes.length) % panes.length;
  setActivePane(entry, panes[next]);
}

// The tile pill reports the sandbox state of the session (green = sandboxed,
// red = not), not the process status; dead sessions' tiles are disposed.
function setSandboxBadge(entry, sandboxed) {
  const pill = entry.tile.querySelector('.pill');
  if (!pill) return;
  pill.textContent = sandboxed ? 'sandboxed' : 'unsandboxed';
  pill.className = `pill pill-${sandboxed ? 'sandboxed' : 'unsandboxed'}`;
  pill.title = sandboxed ? 'Agent runs inside the arapuca sandbox' : 'Agent runs without the arapuca sandbox';
}

function setStatus(entry, status) {
  entry.status = status;
  if (status !== 'running') {
    entry.tile.classList.add('read-only');
    for (const pane of entry.panes) {
      if (pane.term) pane.term.options.disableStdin = true;
    }
    // A terminated session's tile is disposed rather than kept read-only.
    disposeTile(entry);
  }
}

// Send raw bytes to a session PTY; shared by onData and the Shift+Enter path.
function postSessionInput(id, data) {
  if (!id) return Promise.resolve(false);
  return fetch(`/api/sessions/${id}/input`, { method: 'POST', body: data })
    .then(() => true)
    .catch(() => {
      setConn(false);
      return false;
    });
}

// Build the DOM for a pane inside a tile. Terminal panes get a small bar with
// a close button; the agent pane is borderless and shows no extra chrome.
function createPaneElement(entry, { kind, title }) {
  const pane = {
    kind,
    sessionId: null,
    term: null,
    fitAddon: null,
    eventSource: null,
    resizeObserver: null,
    windowResize: null,
    status: 'running',
    el: null,
  };
  const el = document.createElement('div');
  el.className = `pane pane-${kind}`;
  pane.el = el;
  if (kind === 'terminal') {
    const bar = document.createElement('div');
    bar.className = 'pane-bar';
    const label = document.createElement('span');
    label.className = 'pane-title';
    label.textContent = title || 'Terminal';
    const close = document.createElement('button');
    close.type = 'button';
    close.className = 'icon-btn pane-close';
    close.title = 'Close terminal';
    close.setAttribute('aria-label', 'Close terminal');
    close.innerHTML = CLOSE_ICON;
    close.addEventListener('click', () => removeTerminalPane(entry, pane));
    const spacer = document.createElement('div');
    spacer.className = 'spacer';
    bar.append(label, spacer, close);
    el.appendChild(bar);
  }
  const paneBody = document.createElement('div');
  paneBody.className = 'pane-body';
  const termHost = document.createElement('div');
  termHost.className = 'term-host';
  paneBody.appendChild(termHost);
  el.appendChild(paneBody);
  pane.termHost = termHost;
  return pane;
}

// Create the xterm for a pane, wire input, the SSE stream and resize sync.
// `onExit` (a `pane.onExit = fn` assignment also works) is called once the
// process exits so the owning tile decides what to do with the pane.
function wirePane(entry, pane, { onExit } = {}) {
  pane.onExit = onExit || null;
  const term = new Terminal({
    fontFamily: 'Menlo, Monaco, "Courier New", monospace',
    fontSize: 16,
    cursorBlink: true,
    allowProposedApi: true,
    theme: XTERM_THEMES[resolveTheme(getThemeMode())],
  });
  pane.term = term;
  const fitAddon = new FitAddon.FitAddon();
  pane.fitAddon = fitAddon;
  term.loadAddon(fitAddon);
  term.open(pane.termHost);
  // Decline our nav combo before xterm processes/cancels it, so the keydown
  // reaches the window-level listener (xterm would otherwise stopPropagation).
  // Shift+Enter is also declined here: xterm has no modifyOtherKeys support and
  // would emit a bare CR (submit). preventDefault() on the keydown suppresses
  // the keypress that xterm would otherwise turn into a CR; we write the xterm
  // modifyOtherKeys sequence to the PTY ourselves instead (pi-tui and
  // opencode/opentui both match it; see isShiftEnter). Ctrl+Alt+T is declined
  // so the window-level handler can open a terminal pane.
  term.attachCustomKeyEventHandler((e) => {
    if (isShiftEnter(e)) {
      e.preventDefault();
      if (e.type === 'keypress') return false; // no-op: keydown already posted the bytes
      if (pane.status === 'running') postSessionInput(pane.sessionId, SHIFT_ENTER_SEQUENCE);
      return false;
    }
    return !(e.type === 'keydown' && (isNavCombo(e) || isPaneCycleCombo(e) || isTerminalCombo(e)));
  });
  let cols = null,
    rows = null;
  try {
    fitAddon.fit();
    cols = term.cols;
    rows = term.rows;
  } catch (_) {
    /* not laid out yet */
  }
  pane.initialCols = cols;
  pane.initialRows = rows;

  // Focus follows mouse inside a tile: entering a pane makes it the tile's
  // active pane (which also marks the tile active via the tile-level handler).
  pane.el.addEventListener('pointerdown', () => setActivePane(entry, pane), true);
  pane.el.addEventListener('pointerover', (e) => {
    if (drag) return;
    if (e.relatedTarget && pane.el.contains(e.relatedTarget)) return;
    if (mouseFocusSuppressed()) return; // keyboard nav owns focus until the pointer moves
    setActivePane(entry, pane);
  });

  term.onData((data) => {
    if (pane.status !== 'running') return;
    postSessionInput(pane.sessionId, data);
  });

  const sendResize = () => {
    try {
      fitAddon.fit();
    } catch (_) {
      return;
    }
    if (!pane.sessionId) return;
    if (term.cols !== pane.lastCols || term.rows !== pane.lastRows) {
      pane.lastCols = term.cols;
      pane.lastRows = term.rows;
      fetch(`/api/sessions/${pane.sessionId}/resize`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ cols: term.cols, rows: term.rows }),
      }).catch(() => {});
    }
  };
  const ro = new ResizeObserver(() => sendResize());
  ro.observe(pane.termHost);
  window.addEventListener('resize', sendResize);
  pane.resizeObserver = ro;
  pane.windowResize = sendResize;

  pane.attach = (sessionId, { fromPrepare = false } = {}) => {
    pane.sessionId = sessionId;
    pane.lastCols = fromPrepare ? pane.initialCols : null;
    pane.lastRows = fromPrepare ? pane.initialRows : null;
    const es = new EventSource(`/api/sessions/${sessionId}/events`);
    pane.eventSource = es;
    es.addEventListener('output', (e) => {
      try {
        term.write(JSON.parse(e.data).data);
      } catch (_) {
        /* ignore malformed frame */
      }
    });
    es.addEventListener('exit', (e) => {
      let code = null;
      try {
        code = JSON.parse(e.data).code;
      } catch (_) {
        /* ignore */
      }
      term.write(`\r\n\x1b[2m[process exited code ${code}]\x1b[0m\r\n`);
      pane.status = 'exited';
      pane.term.options.disableStdin = true;
      es.close();
      if (pane.onExit) pane.onExit(pane, code);
    });
    es.onerror = () => {
      if (pane.status === 'running') setConn(false);
    };
    // initial resize after layout
    requestAnimationFrame(sendResize);
  };
  return pane;
}

// Number the terminal panes of a tile ("Terminal 1", "Terminal 2", …) so they
// stay identifiable when several are open. Numbers are assigned by pane order,
// so closing one renormalizes the rest.
function renumberTerminals(entry) {
  const terminals = entry.panes.filter((p) => p.kind === 'terminal');
  terminals.forEach((p, i) => {
    const label = p.el.querySelector('.pane-title');
    if (label) label.textContent = `Terminal ${i + 1}`;
  });
}

// Create a wired terminal pane, attach it to the tile and focus it. Used by
// both the button (which opens a new terminal every click) and the reconnect
// path (which passes the existing server session id instead of posting to
// create one). `focus` is false for restored panes so the agent stays active.
function buildTerminalPane(entry, { focus = true } = {}) {
  const pane = createPaneElement(entry, { kind: 'terminal', title: 'Terminal' });
  entry.panes.push(pane);
  entry.tile.querySelector('.tile-body').appendChild(pane.el);
  layout();
  wirePane(entry, pane, {
    onExit: (p) => {
      removeTerminalPane(entry, p, { notifyServer: false });
    },
  });
  renumberTerminals(entry);
  if (focus) setActivePane(entry, pane);
  return pane;
}

// Open a new terminal pane for the tile: POST a terminal session bound to the
// tile's agent session. Every click opens one; the pane's close button (or
// the shell exiting) removes it.
let terminalOpenInflight = false;

async function openTerminalPane(entry) {
  if (terminalOpenInflight) return;
  if (entry.status !== 'running') return;
  // A freshly created tile is on screen before the server has accepted the
  // session; queue the open instead of silently dropping the click.
  if (!entry.tile.dataset.sessionId) {
    entry.pendingTerminalOpen = true;
    return;
  }
  terminalOpenInflight = true;
  try {
    const pane = buildTerminalPane(entry);
    let cols = null,
      rows = null;
    try {
      if (pane.fitAddon) {
        pane.fitAddon.fit();
        cols = pane.term.cols;
        rows = pane.term.rows;
      }
    } catch (_) {
      /* not laid out yet */
    }
    const payload = { kind: 'terminal', parent: entry.tile.dataset.sessionId };
    if (cols !== null && rows !== null) ((payload.cols = cols), (payload.rows = rows));
    let res, body;
    try {
      ({ res, body } = await fetchJSON('/api/sessions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      }));
    } catch (err) {
      removeTerminalPane(entry, pane, { notifyServer: false });
      showToast(`failed to open terminal: ${err}`, { type: 'error' });
      return;
    }
    if (!res.ok) {
      removeTerminalPane(entry, pane, { notifyServer: false });
      showToast((body && body.error) || `failed to open terminal (${res.status})`, { type: 'error' });
      return;
    }
    pane.attach(body.id, { fromPrepare: cols !== null });
  } finally {
    terminalOpenInflight = false;
  }
}

// Detach and remove a terminal pane. The pane is dropped immediately; the
// /close POST goes out in the background so closing never waits on the
// server (which may spend seconds signalling and reaping the shell).
// `notifyServer` is false when the server already told us the process exited.
function removeTerminalPane(entry, pane, { notifyServer = true } = {}) {
  const sessionId = pane.sessionId;
  disposePane(pane);
  const idx = entry.panes.indexOf(pane);
  if (idx >= 0) entry.panes.splice(idx, 1);
  if (entry.activePane === pane) {
    entry.activePane = entry.panes.find((p) => p.kind === 'agent') || entry.panes[0] || null;
  }
  renumberTerminals(entry);
  layout();
  if (entry.status === 'running') focusActivePane(entry);
  if (notifyServer && sessionId) {
    fetch(`/api/sessions/${sessionId}/close`, { method: 'POST' }).catch(() => {
      /* server unreachable */
    });
  }
}

// Build a tile, lay its panes out and open the xterm without contacting the
// server. Returns { tile, entry, pane, term, fitAddon, cols, rows, dispose }.
// cols/rows are the fitted dimensions; they may be null when the addon cannot
// measure yet (e.g. hidden tab), in which case the caller omits them.
function prepareTile(project, agent, name) {
  const frag = tileTemplate.content.cloneNode(true);
  const tile = frag.querySelector('.tile');
  tile.dataset.sessionId = ''; // not known until the server accepts the session
  tile.querySelector('.tile-title').textContent = basename(project);
  tile.querySelector('.tile-title').title = project;
  tile.querySelector('.tile-agent').textContent = agent + (name ? ` · ${name}` : '');
  tilesEl.appendChild(tile);
  const entry = { tile, panes: [], activePane: null, status: 'running' };
  const pane = createPaneElement(entry, { kind: 'agent' });
  entry.panes.push(pane);
  entry.activePane = pane;
  tile.querySelector('.tile-body').appendChild(pane.el);
  updateGrid();
  layoutTilePanes(entry);
  wirePane(entry, pane);

  const dispose = () => {
    for (const p of [...entry.panes]) disposePane(p);
    entry.panes = [];
    tile.remove();
    updateGrid();
  };

  return {
    tile,
    entry,
    pane,
    term: pane.term,
    fitAddon: pane.fitAddon,
    cols: pane.initialCols,
    rows: pane.initialRows,
    dispose,
  };
}

function createTile(session) {
  const fromPrepare = !!session._prepared;
  const prepared = session._prepared || prepareTile(session.project, session.agent, session.name);
  const { tile, entry, pane } = prepared;
  delete session._prepared;
  tile.dataset.sessionId = session.id;
  // `sandboxed` is absent only when the running server predates the field;
  // the sandbox default is enabled, so do not mark those sessions unsandboxed.
  setSandboxBadge(entry, session.sandboxed !== false);

  sessions.set(session.id, entry);
  if (entry.pendingTerminalOpen) {
    delete entry.pendingTerminalOpen;
    openTerminalPane(entry);
  }
  if (activeId === null) setActive(session.id);
  else tile.classList.remove('active');

  pane.attach(session.id, { fromPrepare });

  tile.querySelector('.tile-terminal').addEventListener('click', () => openTerminalPane(entry));

  tile.querySelector('.tile-close').addEventListener('click', async () => {
    let closed = false;
    try {
      const res = await fetch(`/api/sessions/${session.id}/close`, { method: 'POST' });
      closed = res.ok;
    } catch (_) {
      /* server unreachable */
    }
    if (!closed) {
      pane.term.write('\r\n\x1b[2m[close failed; session still running]\x1b[0m\r\n');
      return;
    }
    pane.term.write('\r\n\x1b[2m[session closed]\x1b[0m\r\n');
    setStatus(entry, 'closed');
  });

  // The agent pane is the tile itself: when it exits, the tile goes away
  // (terminals are closed server-side by the cascade in the server).
  pane.onExit = () => {
    if (entry.status !== 'closed') setStatus(entry, 'exited');
  };
}

/* ---------- reconnect: rebuild tiles from server state ---------- */

async function restoreSessions() {
  try {
    const { res, body } = await fetchJSON('/api/sessions');
    if (!res.ok) return;
    // Agent tiles first, then attach their terminal panes.
    for (const s of body.sessions) {
      if (s.status !== 'running') continue; // terminated sessions leave no tile behind
      if (s.workspace !== currentWorkspaceToken) continue;
      if (s.kind === 'terminal') continue;
      if (!sessions.has(s.id)) createTile(s);
      else {
        const entry = sessions.get(s.id);
        if (s.status !== entry.status) setStatus(entry, s.status);
      }
    }
    for (const s of body.sessions) {
      if (s.kind !== 'terminal' || s.status !== 'running') continue;
      if (s.workspace !== currentWorkspaceToken) continue;
      const parent = sessions.get(s.parent_id);
      if (!parent) continue; // parent lives in another workspace or is gone
      if (parent.panes.some((p) => p.kind === 'terminal' && p.sessionId === s.id)) continue;
      const pane = buildTerminalPane(parent, { focus: false });
      pane.attach(s.id);
    }
  } catch (_) {
    /* ignore */
  }
}

bootstrapWorkspace().then(() => {
  restoreSessions();
});
pollHealth();
restorePromptRuns();

/* ---------- settings (global configuration) ---------- */

const settingsBtn = document.getElementById('settings-btn');
const settingsDialog = document.getElementById('settings-dialog');
const helpBtn = document.getElementById('help-btn');
const helpDialog = document.getElementById('help-dialog');
const helpClose = document.getElementById('help-close');
const helpDismiss = document.getElementById('help-dismiss');
const settingsForm = document.getElementById('settings-form');
const settingsPath = document.getElementById('settings-path');
const settingsBanner = document.getElementById('settings-banner');
const settingsTabs = document.getElementById('settings-tabs');
const settingsPanels = document.getElementById('settings-panels');
settingsPanels.addEventListener('input', autoCheckIncludeFromEvent, true);
settingsPanels.addEventListener('change', autoCheckIncludeFromEvent, true);
settingsPanels.addEventListener('click', autoCheckIncludeFromEvent, true);
const settingsErrors = document.getElementById('settings-errors');
const settingsSave = document.getElementById('settings-save');
const settingsCancel = document.getElementById('settings-cancel');
const settingsClose = document.getElementById('settings-close');
const toastEl = document.getElementById('toast');
const settingsTitle = document.getElementById('settings-title');

let settingsState = null; // { mode: 'global'|'project', project, hash, config, custom: [{key, yaml}], schema, path, tab }
let settingsOpenArgs = { mode: 'global', project: null };

function inProjectMode() {
  return !!settingsState && settingsState.mode === 'project';
}

function hasProjectValue(key) {
  return nestedGet(settingsState.config, key) !== undefined;
}

function effectiveValue(field, target) {
  const raw = currentValue(field.key, target);
  if (raw !== undefined) return raw;
  const d = field.default; // from schema; null/undefined means "no built-in default"
  return d === null || d === undefined ? undefined : d;
}

function isEmptyValue(v) {
  return (
    v === undefined ||
    v === null ||
    v === '' ||
    (Array.isArray(v) && v.length === 0) ||
    (!Array.isArray(v) && v !== null && typeof v === 'object' && Object.keys(v).length === 0)
  );
}

function includeKeyChecked(key) {
  const el = settingsPanels.querySelector(`.include-key[data-key="${CSS.escape(key)}"]`);
  return !!el && el.checked;
}

/*
 * In project mode, editing a field checks its "Save to project" box automatically.
 * Covers scalar rows, whole collections (any edit inside a collection checks the
 * collection box) and custom keys. Clicks on the include toggles themselves are
 * ignored so unchecking is possible.
 */
function autoCheckIncludeFromEvent(ev) {
  if (!inProjectMode()) return;
  const target = ev.target;
  if (!(target instanceof Element)) return;
  if (target.closest('.clear-key')) return;
  if (target.closest('.forget-credentials')) return;
  if (target.closest('.include-toggle') || target.classList.contains('include-key')) return;
  const fieldRow = target.closest('.field-row');
  if (fieldRow) {
    const box = fieldRow.querySelector('.include-key[data-key]');
    if (box) box.checked = true;
    return;
  }
  const collection = target.closest('.collection');
  if (collection) {
    const box = collection.querySelector('.include-key[data-key]');
    if (box) box.checked = true;
    return;
  }
  const customRow = target.closest('.custom-row');
  if (customRow) {
    const box = customRow.querySelector('.include-key.custom-include');
    if (box) box.checked = true;
  }
}

function escapeHtml(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

/* Markdown rendering for the prompt dialog's Answer and Prompt tabs.
 * markdown-it parses, highlight.js highlights fenced code, DOMPurify
 * sanitizes the resulting HTML (raw HTML is disabled in the parser and
 * stripped again after the sanitize pass). Interactive form controls are
 * additionally forbidden: agent answers are untrusted content, and a
 * rendered form or button could pose as GUI chrome to phish credentials
 * inside the trusted pane. If any library fails to load, fall back to
 * escaped plain text so the run output stays readable. */
const mdSanitize = window.DOMPurify
  ? (html) =>
      window.DOMPurify.sanitize(html, {
        USE_PROFILES: { html: true },
        ADD_ATTR: ['target'],
        FORBID_TAGS: ['form', 'input', 'button', 'select', 'textarea', 'option'],
      })
  : null;
const md =
  window.markdownit && mdSanitize
    ? window.markdownit({
        html: false,
        linkify: true,
        breaks: true,
        highlight(code, lang) {
          const hljs = window.hljs;
          if (hljs) {
            try {
              if (lang && hljs.getLanguage(lang)) {
                return hljs.highlight(code, { language: lang, ignoreIllegals: true }).value;
              }
              return hljs.highlightAuto(code).value;
            } catch (_) {
              /* fall through to escaped code */
            }
          }
          return escapeHtml(code);
        },
      })
    : null;

// Open rendered links in a new tab without leaking the opener.
if (md) {
  const defaultLinkOpen =
    md.renderer.rules.link_open || ((tokens, idx, options, env, self) => self.renderToken(tokens, idx, options));
  md.renderer.rules.link_open = (tokens, idx, options, env, self) => {
    tokens[idx].attrSet('target', '_blank');
    tokens[idx].attrSet('rel', 'noopener noreferrer');
    return defaultLinkOpen(tokens, idx, options, env, self);
  };
}

function renderMarkdown(text) {
  const source = String(text ?? '');
  if (!md) return escapeHtml(source);
  return mdSanitize(md.render(source));
}

// Set an element's content to rendered Markdown. Plain-text fallback path
// uses escaped HTML with newlines preserved by CSS white-space: pre-wrap.
function setMarkdown(el, text) {
  if (el) el.innerHTML = renderMarkdown(text);
}

function sanitizeKey(key) {
  return key.replace(/[^A-Za-z0-9_]/g, '-');
}

function nestedGet(d, key) {
  let cur = d;
  for (const part of key.split('.')) {
    if (cur == null || typeof cur !== 'object' || !(part in cur)) return undefined;
    cur = cur[part];
  }
  return cur;
}

function nestedSet(d, key, value) {
  const parts = key.split('.');
  let cur = d;
  for (const part of parts.slice(0, -1)) {
    if (typeof cur[part] !== 'object' || cur[part] === null || Array.isArray(cur[part])) cur[part] = {};
    cur = cur[part];
  }
  cur[parts[parts.length - 1]] = value;
}

function nestedDelete(d, key) {
  const parts = key.split('.');
  const chain = [d];
  for (const part of parts.slice(0, -1)) {
    if (typeof chain[chain.length - 1]?.[part] !== 'object' || chain[chain.length - 1]?.[part] === null) return;
    chain.push(chain[chain.length - 1][part]);
  }
  const last = chain[chain.length - 1];
  if (!(parts[parts.length - 1] in last)) return;
  delete last[parts[parts.length - 1]];
  for (let i = chain.length - 1; i > 0; i--) {
    if (Object.keys(chain[i]).length === 0) delete chain[i - 1][parts[i - 1]];
    else break;
  }
}

function structuredCloneSafe(v) {
  return v === undefined ? {} : JSON.parse(JSON.stringify(v));
}

function selectedProjectConfig(state) {
  const out = {};
  for (const group of state.schema.groups) {
    for (const field of group.fields) {
      if (!includeKeyChecked(field.key)) continue;
      const v = effectiveValue(field, state.config); // raw ?? schema default
      if (isEmptyValue(v)) continue;
      nestedSet(out, field.key, structuredCloneSafe(v));
    }
  }
  for (const c of state.schema.collections) {
    if (!includeKeyChecked(c.prefix)) continue;
    const v = nestedGet(state.config, c.prefix);
    if (isEmptyValue(v)) continue;
    nestedSet(out, c.prefix, structuredCloneSafe(v));
  }
  return out;
}

let toastTimer = null;
function showToast(msg, { type } = {}) {
  const isError = type === 'error';
  toastEl.textContent = msg;
  toastEl.classList.toggle('error', isError);
  toastEl.setAttribute('role', isError ? 'alert' : 'status');
  if (toastTimer) {
    clearTimeout(toastTimer);
    toastTimer = null;
  }
  if (typeof toastEl.showPopover === 'function') {
    if (toastEl.matches(':popover-open')) toastEl.hidePopover();
    toastEl.showPopover();
  } else {
    toastEl.hidden = false;
    toastEl.classList.add('show');
  }
  toastTimer = setTimeout(
    () => {
      if (typeof toastEl.hidePopover === 'function') {
        if (toastEl.matches(':popover-open')) toastEl.hidePopover();
      } else {
        toastEl.classList.remove('show');
        toastEl.hidden = true;
      }
      toastTimer = null;
    },
    isError ? 6000 : 3000,
  );
}

function setBanner(text, isError, withReload) {
  settingsBanner.textContent = '';
  if (!text) {
    settingsBanner.hidden = true;
    settingsBanner.classList.remove('error');
    return;
  }
  settingsBanner.hidden = false;
  settingsBanner.classList.toggle('error', !!isError);
  settingsBanner.append(document.createTextNode(text));
  if (withReload) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.textContent = 'Reload';
    btn.addEventListener('click', () => openSettingsDialog(settingsOpenArgs));
    settingsBanner.append(document.createElement('br'), btn);
  }
}

function clearFieldErrors(root) {
  root = root || settingsPanels;
  for (const el of root.querySelectorAll('.field-error')) el.textContent = '';
  for (const el of root.querySelectorAll('.invalid')) el.classList.remove('invalid');
}

function setFieldError(key, message) {
  const row = settingsPanels.querySelector(`[data-key="${CSS.escape(key)}"]`);
  if (!row) return false;
  const err = row.querySelector('.field-error');
  const ctrl = row.querySelector('input:not(.include-key), select, textarea');
  if (err) err.textContent = message;
  if (ctrl) ctrl.classList.add('invalid');
  return true;
}

function setErrorsSummary(errors) {
  if (!errors.length) {
    settingsErrors.hidden = true;
    settingsErrors.textContent = '';
    return;
  }
  settingsErrors.hidden = false;
  settingsErrors.innerHTML =
    '<ul>' +
    errors.map((e) => `<li>${escapeHtml(e.key ? e.key + ': ' : '')}${escapeHtml(e.message)}</li>`).join('') +
    '</ul>';
}

function focusFirstError() {
  const ctrl = settingsPanels.querySelector('.invalid');
  if (!ctrl) return;
  const row = ctrl.closest('[data-key]');
  if (row) {
    const panel = row.closest('.settings-panel');
    if (panel && !panel.classList.contains('active')) activateTab(panel.id.replace(/^panel-/, ''));
    ctrl.scrollIntoView({ block: 'center' });
  }
  ctrl.focus();
}

function activateTab(tabId) {
  for (const btn of settingsTabs.querySelectorAll('.settings-tab')) {
    const on = btn.dataset.tab === tabId;
    btn.classList.toggle('active', on);
    btn.setAttribute('aria-selected', on ? 'true' : 'false');
  }
  for (const panel of settingsPanels.querySelectorAll('.settings-panel')) {
    panel.classList.toggle('active', panel.id === `panel-${tabId}`);
  }
  if (settingsState) settingsState.tab = tabId;
}

function renderTabs(schema) {
  settingsTabs.textContent = '';
  const tabs = schema.groups.map((g) => g.name);
  tabs.push('Profiles', 'Custom keys');
  for (const name of tabs) {
    const id = name === 'Profiles' ? 'profiles' : name === 'Custom keys' ? 'custom' : sanitizeKey(name);
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'settings-tab';
    btn.dataset.tab = id;
    btn.setAttribute('role', 'tab');
    btn.setAttribute('aria-selected', 'false');
    btn.textContent = name;
    btn.addEventListener('click', () => activateTab(id));
    settingsTabs.append(btn);
  }
}

function makeFieldRow(field, opts) {
  opts = opts || {};
  const row = document.createElement('div');
  row.className = 'field-row';
  row.dataset.key = field.key;
  const id = 'f-' + sanitizeKey(field.key);
  const label = document.createElement('label');
  label.htmlFor = id;
  label.innerHTML = escapeHtml(field.label) + (opts.required ? ' <span class="muted">*</span>' : '');
  if (opts.includeKey) {
    const toggle = document.createElement('span');
    toggle.className = 'include-toggle';
    const boxId = 'include-' + sanitizeKey(field.key);
    const box = document.createElement('input');
    box.type = 'checkbox';
    box.id = boxId;
    box.className = 'include-key';
    box.dataset.key = field.key;
    box.checked = hasProjectValue(field.key);
    const caption = document.createElement('label');
    caption.htmlFor = boxId;
    caption.textContent = 'Save to project';
    toggle.append(box, caption);
    row.append(label, toggle);
  } else {
    row.append(label);
  }
  const controlWrap = document.createElement('div');
  controlWrap.className = 'control-wrap';
  row.append(controlWrap);
  const hint = document.createElement('div');
  hint.className = 'hint';
  const err = document.createElement('div');
  err.className = 'field-error';
  row.append(hint, err);
  return { row, controlWrap, hint, err, id };
}

function currentValue(key, target) {
  return nestedGet(target || settingsState.config, key);
}

function writeValue(key, value, target) {
  const t = target || settingsState.config;
  if (value === undefined) nestedDelete(t, key);
  else nestedSet(t, key, value);
}

/* --- individual control builders (append into controlWrap) --- */

function buildTriBool(field, wrap, target) {
  const eff = effectiveValue(field, target);
  let state = eff === true ? 'true' : eff === false ? 'false' : 'unset';
  const span = document.createElement('span');
  span.className = 'tri';
  const input = document.createElement('input');
  input.type = 'checkbox';
  input.id = 'f-' + sanitizeKey(field.key);
  const caption = document.createElement('span');
  caption.className = 'tri-state';
  const apply = () => {
    input.indeterminate = state === 'unset';
    input.checked = state === 'true';
    caption.textContent = state;
  };
  input.addEventListener('click', () => {
    state = state === 'unset' ? 'true' : state === 'true' ? 'false' : 'unset';
    apply();
    writeValue(field.key, state === 'unset' ? undefined : state === 'true', target);
  });
  apply();
  span.append(input, caption);
  wrap.append(span);
  return {
    apply,
    getState: () => state,
    setState: (v) => {
      state = v;
      apply();
    },
  };
}

function buildSelect(field, wrap, target) {
  const eff = effectiveValue(field, target);
  const select = document.createElement('select');
  select.id = 'f-' + sanitizeKey(field.key);
  const unset = document.createElement('option');
  unset.value = '';
  unset.textContent = '(unset)';
  select.append(unset);
  const choices = field.choices || [];
  for (const choice of choices) {
    const opt = document.createElement('option');
    opt.value = choice;
    opt.textContent = choice;
    select.append(opt);
  }
  if (typeof eff === 'string' && eff !== '' && !choices.includes(eff)) {
    const opt = document.createElement('option');
    opt.value = eff;
    opt.textContent = `${eff} (not a listed choice)`;
    select.append(opt);
  }
  select.value = typeof eff === 'string' ? eff : '';
  select.addEventListener('change', () => {
    writeValue(field.key, select.value === '' ? undefined : select.value, target);
  });
  wrap.append(select);
  return select;
}

function buildTextInput(field, wrap, target) {
  const eff = effectiveValue(field, target);
  const input = document.createElement('input');
  input.type = 'text';
  input.id = 'f-' + sanitizeKey(field.key);
  input.autocomplete = 'off';
  input.spellcheck = false;
  if (eff !== undefined && eff !== null) input.value = String(eff);
  input.addEventListener('input', () => {
    const v = input.value;
    writeValue(field.key, v === '' ? undefined : v, target);
  });
  wrap.append(input);
  return input;
}

const INT_RE = /^-?[0-9]+$/;
const FLOAT_RE = /^-?[0-9]+(\.[0-9]+)?$/;

function buildNumberInput(field, wrap, target) {
  const eff = effectiveValue(field, target);
  const input = document.createElement('input');
  input.type = 'text';
  input.inputMode = 'decimal';
  input.id = 'f-' + sanitizeKey(field.key);
  input.autocomplete = 'off';
  if (typeof eff === 'number' && Number.isFinite(eff)) input.value = String(eff);
  input.addEventListener('input', () => {
    const v = input.value.trim();
    const parsed = field.widget === 'int' ? parseInt(v, 10) : parseFloat(v);
    if (v !== '' && Number.isFinite(parsed)) writeValue(field.key, parsed, target);
    else if (v === '') writeValue(field.key, undefined, target);
  });
  wrap.append(input);
  return input;
}

function buildApiKey(field, wrap, target) {
  const raw = currentValue(field.key, target);
  const box = document.createElement('div');
  box.className = 'api-key';
  const select = document.createElement('select');
  select.id = 'f-' + sanitizeKey(field.key);
  for (const [value, label] of [
    ['', '(unset)'],
    ['environment', 'environment'],
    ['keychain', 'keychain'],
  ]) {
    const opt = document.createElement('option');
    opt.value = value;
    opt.textContent = label;
    select.append(opt);
  }
  const envName = document.createElement('input');
  envName.type = 'text';
  envName.placeholder = 'VARIABLE_NAME';
  envName.autocomplete = 'off';
  const svc = document.createElement('input');
  svc.type = 'text';
  svc.placeholder = 'service';
  svc.autocomplete = 'off';
  const acct = document.createElement('input');
  acct.type = 'text';
  acct.placeholder = 'account';
  acct.autocomplete = 'off';
  const envRow = document.createElement('div');
  envRow.className = 'list-row';
  envRow.append(envName);
  const keyRow = document.createElement('div');
  keyRow.className = 'list-rows';
  keyRow.append(svc, acct);
  const sync = () => {
    const mode = select.value;
    envRow.hidden = mode !== 'environment';
    keyRow.hidden = mode !== 'keychain';
  };
  const write = () => {
    const mode = select.value;
    if (mode === '') {
      writeValue(field.key, undefined, target);
      return;
    }
    if (mode === 'environment') {
      const name = envName.value.trim();
      writeValue(field.key, name ? { source: 'environment', name } : undefined, target);
      return;
    }
    const s = svc.value.trim(),
      a = acct.value.trim();
    writeValue(field.key, s && a ? { source: 'keychain', service: s, account: a } : undefined, target);
  };
  if (raw && typeof raw === 'object' && !Array.isArray(raw)) {
    if (raw.source === 'environment') {
      select.value = 'environment';
      envName.value = typeof raw.name === 'string' ? raw.name : '';
    } else if (raw.source === 'keychain') {
      select.value = 'keychain';
      svc.value = typeof raw.service === 'string' ? raw.service : '';
      acct.value = typeof raw.account === 'string' ? raw.account : '';
    }
  }
  select.addEventListener('change', () => {
    sync();
    write();
  });
  for (const el of [envName, svc, acct])
    el.addEventListener('input', () => {
      write();
    });
  sync();
  box.append(select, envRow, keyRow);
  wrap.append(box);
  return { select, envName, svc, acct, write, sync };
}

function buildStringList(field, wrap, target) {
  const raw = currentValue(field.key, target);
  let items = Array.isArray(raw) ? raw.filter((v) => typeof v === 'string') : [];
  const list = document.createElement('div');
  list.className = 'list-rows';
  const render = () => {
    list.textContent = '';
    items.forEach((entry, index) => {
      const rowEl = document.createElement('div');
      rowEl.className = 'list-row';
      const input = document.createElement('input');
      input.type = 'text';
      input.value = entry;
      input.autocomplete = 'off';
      const remove = document.createElement('button');
      remove.type = 'button';
      remove.textContent = '×';
      remove.className = 'danger';
      remove.addEventListener('click', () => {
        items.splice(index, 1);
        write();
        render();
      });
      input.addEventListener('input', () => {
        items[index] = input.value;
        write();
      });
      rowEl.append(input, remove);
      list.append(rowEl);
    });
  };
  const write = () => {
    const cleaned = items.map((s) => s.trim()).filter(Boolean);
    writeValue(field.key, cleaned.length ? cleaned : undefined, target);
  };
  const add = document.createElement('button');
  add.type = 'button';
  add.textContent = 'Add directory';
  add.addEventListener('click', () => {
    items.push('');
    render();
    write();
  });
  render();
  wrap.append(list, add);
  return { list, write };
}

/* --- field row dispatch --- */

function renderScalarField(field, parent) {
  const { row, controlWrap, hint } = makeFieldRow(field, { includeKey: inProjectMode() });
  let control = null;
  if (field.widget === 'tribool') control = buildTriBool(field, controlWrap);
  else if (field.widget === 'select') control = buildSelect(field, controlWrap);
  else if (field.widget === 'int' || field.widget === 'float') control = buildNumberInput(field, controlWrap);
  else if (field.widget === 'context') {
    control = buildTextInput(field, controlWrap);
    hint.textContent = 'accepts e.g. 65536, 64k, 1m';
  } else if (field.widget === 'api_key') control = buildApiKey(field, controlWrap);
  else if (field.widget === 'string_list') control = buildStringList(field, controlWrap);
  else if (field.widget === 'text') control = buildTextInput(field, controlWrap);
  else control = buildTextInput(field, controlWrap);
  const clear = document.createElement('button');
  clear.type = 'button';
  clear.className = 'linklike clear-key';
  clear.textContent = 'Clear';
  clear.title = inProjectMode()
    ? 'Remove this override; the global value or built-in default applies'
    : 'Delete this key; the built-in default applies';
  clear.addEventListener('click', () => {
    if (nestedGet(settingsState.config, field.key) !== undefined) settingsState.cleared = true;
    nestedDelete(settingsState.config, field.key);
    const tab = settingsState.tab;
    renderSettingsDialog();
    if (tab) activateTab(tab);
    else activateTab(settingsTabs.querySelector('.settings-tab')?.dataset.tab || 'Server');
  });
  controlWrap.append(clear);
  if (field.key === 'server.cache_credentials') {
    const forget = document.createElement('button');
    forget.type = 'button';
    forget.className = 'linklike forget-credentials';
    forget.textContent = 'Forget credentials';
    forget.title =
      'Drop every keychain credential cached by this server process (nothing is deleted from the keychain)';
    forget.addEventListener('click', () => forgetCachedCredentials(forget));
    controlWrap.append(forget);
    hint.textContent = 'Cached keys live in memory for this server process only';
  }
  if (field.widget === 'text' && field.kind === 'url')
    hint.textContent = 'https endpoint; credentials, query and fragment are rejected';
  parent.append(row);
  return control;
}

function renderGroupPanel(group) {
  const panel = document.createElement('div');
  panel.className = 'settings-panel';
  panel.id = 'panel-' + sanitizeKey(group.name);
  panel.setAttribute('role', 'tabpanel');
  for (const field of group.fields) renderScalarField(field, panel);
  return panel;
}

/* --- collections --- */

const INT_MEMBER_MIN = { memory_mb: 1, cpus: 1, pids: 1, timeout: 0 };
const PROFILE_NAME_RE = /^[A-Za-z0-9_]+$/;
const PROVIDER_ID_RE = /^[A-Za-z0-9_-]+$/;
const ENV_NAME_RE = /^[A-Za-z_][A-Za-z0-9_]*$/;
const VOLUME_RE = /^(\/|~\/).*(:ro)?$/;

function makeMemberRow(member, entry, prefix) {
  const key = `${prefix}.${member.key}`;
  const row = document.createElement('div');
  row.className = 'member-row';
  row.dataset.key = key;
  const id = 'f-' + sanitizeKey(key);
  const label = document.createElement('label');
  label.htmlFor = id;
  label.innerHTML = escapeHtml(member.label) + (member.required ? ' <span class="muted">*</span>' : '');
  const controlWrap = document.createElement('div');
  const control = buildMemberControl(member, controlWrap, entry, prefix);
  row.append(label, controlWrap);
  const err = document.createElement('div');
  err.className = 'field-error';
  row.append(err);
  return { row, control, err };
}

function buildMemberControl(member, wrap, entry, prefix) {
  const key = `${prefix}.${member.key}`;
  const raw = nestedGet(entry, member.key);
  if (member.widget === 'tribool') return buildTriBool({ ...member, key: member.key }, wrap, entry);
  if (member.widget === 'select') return buildSelect({ ...member, key: member.key }, wrap, entry);
  if (member.widget === 'float' || member.widget === 'int') {
    const input = document.createElement('input');
    input.type = 'text';
    input.inputMode = 'decimal';
    input.id = 'f-' + sanitizeKey(key);
    input.autocomplete = 'off';
    if (typeof raw === 'number') input.value = String(raw);
    if (member.minimum !== null && member.minimum !== undefined) input.min = String(member.minimum);
    input.addEventListener('input', () => {
      const v = input.value.trim();
      const parsed = member.widget === 'int' ? parseInt(v, 10) : parseFloat(v);
      if (v !== '' && Number.isFinite(parsed)) writeValue(member.key, parsed, entry);
      else if (v === '') writeValue(member.key, undefined, entry);
    });
    wrap.append(input);
    return input;
  }
  if (member.widget === 'api_key') return buildApiKey({ ...member, key: member.key }, wrap, entry);
  if (member.widget === 'volume_list' || member.widget === 'env_map' || member.widget === 'models_table') return null;
  const input = document.createElement('input');
  input.type = 'text';
  input.id = 'f-' + sanitizeKey(key);
  input.autocomplete = 'off';
  input.spellcheck = false;
  if (typeof raw === 'string') input.value = raw;
  else if (typeof raw === 'number' || typeof raw === 'boolean') input.value = String(raw);
  input.addEventListener('input', () => {
    writeValue(member.key, input.value === '' ? undefined : input.value, entry);
  });
  wrap.append(input);
  return input;
}

function buildSimpleListRows(entry, memberKey, placeholder) {
  const container = document.createElement('div');
  const list = document.createElement('div');
  list.className = 'list-rows';
  const raw = nestedGet(entry, memberKey);
  let items = Array.isArray(raw) ? raw.filter((v) => typeof v === 'string') : [];
  const write = () => {
    const cleaned = items.map((s) => s.trim()).filter(Boolean);
    if (cleaned.length) nestedSet(entry, memberKey, cleaned);
    else nestedDelete(entry, memberKey);
  };
  const render = () => {
    list.textContent = '';
    items.forEach((entryValue, index) => {
      const rowEl = document.createElement('div');
      rowEl.className = 'list-row';
      const input = document.createElement('input');
      input.type = 'text';
      input.value = entryValue;
      input.placeholder = placeholder || '';
      input.autocomplete = 'off';
      const remove = makeTrashButton('Remove volume');
      remove.addEventListener('click', () => {
        items.splice(index, 1);
        write();
        render();
      });
      input.addEventListener('input', () => {
        items[index] = input.value;
        write();
      });
      rowEl.append(input, remove);
      list.append(rowEl);
    });
  };
  const add = document.createElement('button');
  add.type = 'button';
  add.textContent = 'Add';
  add.addEventListener('click', () => {
    items.push('');
    render();
    write();
  });
  render();
  container.append(list, add);
  return container;
}

function buildEnvironmentRows(entry) {
  const container = document.createElement('div');
  const list = document.createElement('div');
  list.className = 'list-rows';
  const raw = nestedGet(entry, 'environment');
  let rows =
    raw && typeof raw === 'object' && !Array.isArray(raw)
      ? Object.entries(raw).map(([k, v]) => ({ key: k, value: String(v) }))
      : [];
  const write = () => {
    const obj = {};
    for (const row of rows) {
      const k = row.key.trim();
      if (k) obj[k] = row.value;
    }
    if (Object.keys(obj).length) nestedSet(entry, 'environment', obj);
    else nestedDelete(entry, 'environment');
  };
  const render = () => {
    list.textContent = '';
    rows.forEach((row, index) => {
      const rowEl = document.createElement('div');
      rowEl.className = 'list-row';
      const k = document.createElement('input');
      k.type = 'text';
      k.placeholder = 'KEY';
      k.value = row.key;
      k.autocomplete = 'off';
      const eq = document.createElement('span');
      eq.textContent = '=';
      const v = document.createElement('input');
      v.type = 'text';
      v.placeholder = 'VALUE';
      v.value = row.value;
      v.autocomplete = 'off';
      const remove = document.createElement('button');
      remove.type = 'button';
      remove.textContent = '×';
      remove.className = 'danger';
      remove.addEventListener('click', () => {
        rows.splice(index, 1);
        write();
        render();
      });
      k.addEventListener('input', () => {
        rows[index].key = k.value;
        write();
      });
      v.addEventListener('input', () => {
        rows[index].value = v.value;
        write();
      });
      rowEl.append(k, eq, v, remove);
      list.append(rowEl);
    });
  };
  const add = document.createElement('button');
  add.type = 'button';
  add.textContent = 'Add variable';
  add.addEventListener('click', () => {
    rows.push({ key: '', value: '' });
    render();
    write();
  });
  render();
  container.append(list, add);
  return container;
}

/* --- models table editor --- */

const MODEL_PROTOCOLS = ['openai-completions', 'openai-responses', 'anthropic-messages'];

function buildModelsTable(entry) {
  const container = document.createElement('div');
  let rows = Array.isArray(entry.models)
    ? entry.models.filter((m) => m && typeof m === 'object').map((m) => ({ ...m }))
    : [];
  const table = document.createElement('table');
  table.className = 'models-table';
  const thead = document.createElement('thead');
  thead.innerHTML =
    '<tr><th>id *</th><th>name</th><th>protocol</th><th>context_window</th><th>max_output_tokens</th><th>reasoning</th><th>supports_developer_role</th><th></th></tr>';
  table.append(thead);
  const tbody = document.createElement('tbody');
  table.append(tbody);
  const write = () => {
    const cleaned = rows
      .map((r) => {
        const out = { ...r };
        for (const k of Object.keys(out)) {
          if (out[k] === '' || out[k] === undefined) delete out[k];
        }
        if (typeof out.id === 'string') out.id = out.id.trim();
        return out;
      })
      .filter((r) => Object.keys(r).length > 0);
    if (cleaned.length) nestedSet(entry, 'models', cleaned);
    else nestedDelete(entry, 'models');
  };
  const triCell = (row, key) => {
    const td = document.createElement('td');
    let state = row[key] === true ? 'true' : row[key] === false ? 'false' : 'unset';
    const input = document.createElement('input');
    input.type = 'checkbox';
    const apply = () => {
      input.indeterminate = state === 'unset';
      input.checked = state === 'true';
    };
    input.addEventListener('click', () => {
      state = state === 'unset' ? 'true' : state === 'true' ? 'false' : 'unset';
      apply();
      if (state === 'unset') delete row[key];
      else row[key] = state === 'true';
      write();
    });
    apply();
    td.append(input);
    return td;
  };
  const textCell = (row, key, placeholder) => {
    const td = document.createElement('td');
    const input = document.createElement('input');
    input.type = 'text';
    input.placeholder = placeholder || '';
    input.autocomplete = 'off';
    if (row[key] !== undefined) input.value = String(row[key]);
    input.addEventListener('input', () => {
      const v = input.value.trim();
      if (v === '') delete row[key];
      else row[key] = v;
      write();
    });
    td.append(input);
    return td;
  };
  const protocolCell = (row) => {
    const td = document.createElement('td');
    const select = document.createElement('select');
    const unset = document.createElement('option');
    unset.value = '';
    unset.textContent = '(inherit)';
    select.append(unset);
    for (const p of MODEL_PROTOCOLS) {
      const opt = document.createElement('option');
      opt.value = p;
      opt.textContent = p;
      select.append(opt);
    }
    select.value = typeof row.protocol === 'string' ? row.protocol : '';
    select.addEventListener('change', () => {
      if (select.value === '') delete row.protocol;
      else row.protocol = select.value;
      write();
    });
    td.append(select);
    return td;
  };
  const render = () => {
    tbody.textContent = '';
    rows.forEach((row, index) => {
      const tr = document.createElement('tr');
      tr.dataset.modelIndex = String(index);
      const idCell = textCell(row, 'id', 'model-id');
      const removeCell = document.createElement('td');
      const remove = document.createElement('button');
      remove.type = 'button';
      remove.textContent = '×';
      remove.className = 'danger';
      remove.addEventListener('click', () => {
        rows.splice(index, 1);
        write();
        render();
      });
      removeCell.append(remove);
      tr.append(
        idCell,
        textCell(row, 'name', 'display name'),
        protocolCell(row),
        textCell(row, 'context_window', 'e.g. 64k'),
        textCell(row, 'max_output_tokens', 'e.g. 4k'),
        triCell(row, 'reasoning'),
        triCell(row, 'supports_developer_role'),
        removeCell,
      );
      tbody.append(tr);
    });
  };
  const add = document.createElement('button');
  add.type = 'button';
  add.textContent = 'Add model';
  add.addEventListener('click', () => {
    rows.push({ id: '' });
    render();
  });
  render();
  container.append(table, add);
  return container;
}

/* --- collections rendering --- */

function collectionConfig(collection) {
  return nestedGet(settingsState.config, collection.prefix) || {};
}

function renderCollectionSection(collection) {
  const section = document.createElement('details');
  section.className = 'collection';
  section.open = collection.kind === 'inference_profiles';
  const summary = document.createElement('summary');
  const titleText = document.createElement('span');
  titleText.textContent = collection.title;
  const entries = collectionConfig(collection);
  const count = document.createElement('span');
  count.className = 'muted collection-count';
  const n = Object.keys(entries).length;
  count.textContent = ` (${n})`;
  count.dataset.count = String(n);
  if (inProjectMode()) {
    const toggle = document.createElement('label');
    toggle.className = 'include-toggle collection-include';
    const boxId = 'include-collection-' + sanitizeKey(collection.prefix);
    const box = document.createElement('input');
    box.type = 'checkbox';
    box.id = boxId;
    box.className = 'include-key';
    box.dataset.key = collection.prefix;
    box.checked = hasProjectValue(collection.prefix);
    const caption = document.createElement('span');
    caption.textContent = 'Save to project';
    toggle.append(box, caption);
    toggle.addEventListener('click', (ev) => ev.stopPropagation());
    summary.append(toggle);
  }
  summary.append(titleText, count);
  section.append(summary);
  const body = document.createElement('div');
  body.className = 'collection-body';
  section.append(body);

  for (const name of Object.keys(entries)) {
    body.append(renderCollectionEntry(collection, name, entries[name]));
  }

  const addRow = document.createElement('div');
  addRow.className = 'entry-head';
  const input = document.createElement('input');
  input.type = 'text';
  input.placeholder = collection.kind === 'cloud_providers' ? 'provider id' : 'profile name';
  input.autocomplete = 'off';
  input.spellcheck = false;
  const addBtn = document.createElement('button');
  addBtn.type = 'button';
  addBtn.textContent = collection.kind === 'cloud_providers' ? 'Add provider' : 'Add profile';
  const addErr = document.createElement('div');
  addErr.className = 'field-error';
  addBtn.addEventListener('click', () => {
    const name = input.value.trim();
    const err = validateCollectionName(collection, name, Object.keys(collectionConfig(collection)));
    addErr.textContent = err || '';
    if (err) return;
    nestedSet(settingsState.config, `${collection.prefix}.${name}`, {});
    input.value = '';
    rerenderCollections();
  });
  addRow.append(input, addBtn);
  body.append(addRow, addErr);
  return section;
}

function validateCollectionName(collection, name, existing) {
  const re = collection.kind === 'cloud_providers' ? PROVIDER_ID_RE : PROFILE_NAME_RE;
  if (!name) return 'name must not be empty';
  if (!re.test(name))
    return collection.kind === 'cloud_providers'
      ? "id must contain only letters, digits, '_' or '-'"
      : "name must be alphanumeric/underscore and not 'default' or 'active'";
  if (collection.kind !== 'cloud_providers' && (name === 'default' || name === 'active')) {
    return "name must not be 'default' or 'active'";
  }
  if (existing.includes(name)) return `${name} already exists`;
  return null;
}

function renderCollectionEntry(collection, name, entry) {
  const wrap = document.createElement('div');
  wrap.className = 'entry';
  wrap.dataset.key = `${collection.prefix}.${name}`;
  const head = document.createElement('div');
  head.className = 'entry-head';
  const title = document.createElement('span');
  title.className = 'entry-title';
  if (collection.kind === 'inference_profiles') {
    const model = nestedGet(entry, 'model');
    title.textContent = typeof model === 'string' && model ? model : '(unset model)';
  } else if (collection.kind === 'sandbox_profiles') {
    title.textContent = name;
  } else {
    const providerName = nestedGet(entry, 'name');
    title.textContent = typeof providerName === 'string' && providerName ? `${name} · ${providerName}` : name;
  }
  const spacer = document.createElement('div');
  spacer.className = 'spacer';
  const removeWrap = document.createElement('span');
  const removeBtn = document.createElement('button');
  removeBtn.type = 'button';
  removeBtn.className = 'danger';
  removeBtn.textContent = 'Remove';
  removeBtn.addEventListener('click', () => {
    removeWrap.textContent = '';
    const confirm = document.createElement('span');
    confirm.className = 'confirm-remove';
    const q = document.createElement('span');
    q.textContent = `Remove ${name}?`;
    const yes = document.createElement('button');
    yes.type = 'button';
    yes.className = 'danger';
    yes.textContent = 'Remove';
    const no = document.createElement('button');
    no.type = 'button';
    no.textContent = 'Keep';
    yes.addEventListener('click', () => {
      nestedDelete(settingsState.config, `${collection.prefix}.${name}`);
      rerenderCollections();
    });
    no.addEventListener('click', () => {
      removeWrap.textContent = '';
      removeWrap.append(removeBtn);
    });
    confirm.append(q, yes, no);
    removeWrap.append(confirm);
  });
  removeWrap.append(removeBtn);
  head.append(title, spacer, removeWrap);
  wrap.append(head);

  for (const member of collection.members) {
    if (member.widget === 'readonly') continue;
    if (member.widget === 'volume_list') {
      const key = `${collection.prefix}.${name}.volume`;
      const row = document.createElement('div');
      row.className = 'member-row';
      row.dataset.key = key;
      const label = document.createElement('label');
      label.textContent = 'Volume';
      const controlWrap = document.createElement('div');
      controlWrap.append(buildSimpleListRows(entry, 'volume', '/path[:ro]'));
      const err = document.createElement('div');
      err.className = 'field-error';
      row.append(label, controlWrap, err);
      wrap.append(row);
      continue;
    }
    if (member.widget === 'env_map') {
      const key = `${collection.prefix}.${name}.environment`;
      const row = document.createElement('div');
      row.className = 'member-row';
      row.dataset.key = key;
      const label = document.createElement('label');
      label.textContent = 'Environment';
      const controlWrap = document.createElement('div');
      controlWrap.append(buildEnvironmentRows(entry));
      const err = document.createElement('div');
      err.className = 'field-error';
      row.append(label, controlWrap, err);
      wrap.append(row);
      continue;
    }
    if (member.widget === 'models_table') {
      const key = `${collection.prefix}.${name}.models`;
      const row = document.createElement('div');
      row.className = 'member-row';
      row.dataset.key = key;
      const label = document.createElement('label');
      label.textContent = 'Models';
      const controlWrap = document.createElement('div');
      controlWrap.append(buildModelsTable(entry));
      const err = document.createElement('div');
      err.className = 'field-error';
      row.append(label, controlWrap, err);
      wrap.append(row);
      continue;
    }
    const { row } = makeMemberRow(member, entry, `${collection.prefix}.${name}`);
    wrap.append(row);
  }
  return wrap;
}

function rerenderCollections() {
  const panel = settingsPanels.querySelector('#panel-profiles');
  if (!panel) return;
  panel.textContent = '';
  for (const collection of settingsState.schema.collections) {
    panel.append(renderCollectionSection(collection));
  }
}

function renderProfilesPanel(schema) {
  const panel = document.createElement('div');
  panel.className = 'settings-panel';
  panel.id = 'panel-profiles';
  panel.setAttribute('role', 'tabpanel');
  for (const collection of schema.collections) {
    panel.append(renderCollectionSection(collection));
  }
  return panel;
}

/* --- custom keys tab --- */

function managedPrefixes() {
  return settingsState.schema.collections.map((c) => c.prefix);
}

function managedKeys() {
  const keys = new Set();
  for (const group of settingsState.schema.groups) for (const f of group.fields) keys.add(f.key);
  for (const prefix of managedPrefixes()) keys.add(prefix);
  return keys;
}

function renderCustomPanel() {
  const panel = document.createElement('div');
  panel.className = 'settings-panel';
  panel.id = 'panel-custom';
  panel.setAttribute('role', 'tabpanel');
  const intro = document.createElement('p');
  intro.className = 'muted';
  intro.textContent = 'Keys below are not managed by Arkai; values are YAML. Invalid YAML blocks save.';
  panel.append(intro);
  const listEl = document.createElement('div');
  listEl.className = 'custom-list';
  panel.append(listEl);

  const renderRows = () => {
    listEl.textContent = '';
    settingsState.custom.forEach((entry, index) => {
      const row = document.createElement('div');
      row.className = 'custom-row';
      row.dataset.key = entry.key;
      if (inProjectMode()) {
        const box = document.createElement('input');
        box.type = 'checkbox';
        box.className = 'include-key custom-include';
        box.dataset.key = entry.key;
        box.checked = true;
        row.append(box);
      }
      const keyInput = document.createElement('input');
      keyInput.type = 'text';
      keyInput.value = entry.key;
      keyInput.readOnly = true;
      keyInput.className = 'monospace';
      const textarea = document.createElement('textarea');
      textarea.rows = 2;
      textarea.value = entry.yaml;
      textarea.spellcheck = false;
      textarea.addEventListener('input', () => {
        settingsState.custom[index].yaml = textarea.value;
      });
      const remove = document.createElement('button');
      remove.type = 'button';
      remove.textContent = '×';
      remove.className = 'danger';
      remove.addEventListener('click', () => {
        settingsState.custom.splice(index, 1);
        renderRows();
      });
      row.append(keyInput, textarea, remove);
      listEl.append(row);
    });
  };
  renderRows();

  const addRow = document.createElement('div');
  addRow.className = 'entry-head';
  const input = document.createElement('input');
  input.type = 'text';
  input.placeholder = 'dotted.key';
  input.autocomplete = 'off';
  input.spellcheck = false;
  const addBtn = document.createElement('button');
  addBtn.type = 'button';
  addBtn.textContent = 'Add';
  const addErr = document.createElement('div');
  addErr.className = 'field-error';
  addBtn.addEventListener('click', () => {
    const key = input.value.trim();
    const problem = validateCustomKeyClient(key);
    addErr.textContent = problem || '';
    if (problem) return;
    settingsState.custom.push({ key, yaml: '' });
    input.value = '';
    renderRows();
  });
  addRow.append(input, addBtn);
  panel.append(addRow, addErr);
  return panel;
}

/* --- open / fetch --- */

function isGlobalOnlyKey(key) {
  const k = String(key || '').trim();
  return k === 'server' || k.startsWith('server.');
}

function isGlobalOnlyEntry(entry) {
  return !!(entry && (entry.global_only || isGlobalOnlyKey(entry.key)));
}

function validateCustomKeyClient(key) {
  const k = key.trim();
  if (!k) return 'key must not be empty';
  if (k.split('.').some((p) => !p)) return 'key segments must not be empty';
  if (inProjectMode() && isGlobalOnlyKey(k)) return 'server.* is a global setting; set it in the global configuration';
  const managed = managedKeys();
  if (managed.has(k)) return 'key is already managed by Arkai; edit it in its group instead';
  for (const prefix of managedPrefixes()) {
    if (k.startsWith(prefix + '.')) return 'keys inside a profile are added from the profile editor';
  }
  for (const m of managed) {
    if (m.startsWith(k + '.')) return 'key is a prefix of a managed key; edit the group instead';
  }
  return null;
}

function openSettingsDialog(args) {
  args = args || { mode: 'global' };
  const mode = args.mode === 'project' ? 'project' : 'global';
  const project = mode === 'project' ? args.project : null;
  settingsOpenArgs = { mode, project };
  const base = mode === 'project' ? `/api/project-config?project=${encodeURIComponent(project)}` : '/api/global-config';
  const label = mode === 'project' ? 'project' : 'global';
  settingsDialog.classList.toggle('project-mode', mode === 'project');
  settingsTitle.textContent = mode === 'project' ? 'Project configuration' : 'Global configuration';
  apiCall(base, { method: 'GET' })
    .then(({ res, body }) => {
      settingsPanels.textContent = '';
      settingsTabs.textContent = '';
      settingsErrors.hidden = true;
      if (res.status === 200 && body && body.schema) {
        settingsState = {
          mode,
          project: body.project || null,
          hash: body.hash,
          config: structuredCloneSafe(body.config),
          custom: Array.isArray(body.custom_keys)
            ? body.custom_keys
                .filter((e) => !(mode === 'project' && isGlobalOnlyEntry(e)))
                .map((e) => ({ key: e.key, yaml: e.yaml }))
            : [],
          schema: body.schema,
          path: body.path,
          tab: null,
          cleared: false,
        };
        settingsPath.textContent = body.path || '';
        setBanner(null);
        settingsSave.disabled = false;
        renderSettingsDialog();
        settingsDialog.showModal();
        activateTab(settingsTabs.querySelector('.settings-tab')?.dataset.tab || 'Agent');
        return;
      }
      if (res.status === 422 && body) {
        settingsState = null;
        settingsPath.textContent = (body && body.path) || '';
        setBanner((body && body.error) || `The ${label} configuration file could not be loaded.`, true);
        settingsSave.disabled = true;
        settingsDialog.showModal();
        return;
      }
      settingsState = null;
      settingsPath.textContent = '';
      setBanner((body && body.error) || `failed to load ${label} configuration (${res.status})`, true);
      settingsSave.disabled = true;
      settingsDialog.showModal();
    })
    .catch((err) => {
      settingsState = null;
      setBanner(`failed to load ${label} configuration: ${err}`, true);
      settingsSave.disabled = true;
      settingsDialog.showModal();
    });
}

function openSettings() {
  openSettingsDialog({ mode: 'global' });
}

function renderSettingsDialog() {
  settingsPanels.textContent = '';
  renderTabs(settingsState.schema);
  for (const group of settingsState.schema.groups) {
    settingsPanels.append(renderGroupPanel(group));
  }
  settingsPanels.append(renderProfilesPanel(settingsState.schema));
  settingsPanels.append(renderCustomPanel());
}

async function apiCall(path, options) {
  options = options || {};
  const res = await fetch(path, options);
  let body = null;
  try {
    body = await res.json();
  } catch (_) {
    /* no body */
  }
  return { res, body };
}

/* --- validation --- */

const CONTEXT_RE = /^[0-9]+[km]?$/i;

function fieldRowError(row, message) {
  const err = row.querySelector('.field-error');
  const ctrl = row.querySelector('input:not(.include-key), select, textarea');
  if (err) err.textContent = message;
  if (ctrl) ctrl.classList.add('invalid');
}

function owningCollection(key) {
  if (!settingsState) return null;
  for (const c of settingsState.schema.collections) {
    if (key === c.prefix || key.startsWith(c.prefix + '.')) return c;
  }
  return null;
}

function collectionExcluded(prefix) {
  return inProjectMode() && !includeKeyChecked(prefix);
}

function validateSettingsClient() {
  const errors = [];
  const projectMode = inProjectMode();
  for (const row of settingsPanels.querySelectorAll('.field-row[data-key], .member-row[data-key]')) {
    const key = row.dataset.key;
    if (projectMode) {
      if (row.classList.contains('field-row')) {
        if (!includeKeyChecked(key)) continue;
      } else {
        const owner = owningCollection(key);
        if (owner && !includeKeyChecked(owner.prefix)) continue;
      }
    }
    const field = fieldForRow(key, row);
    const ctrl = row.querySelector('input:not(.include-key), select, textarea');
    if (!ctrl) continue;
    const message = validateControl(field, ctrl, key);
    if (message) {
      fieldRowError(row, message);
      errors.push({ key, message });
    }
  }
  // members of collections: required model + float bounds + models table ids
  if (!collectionExcluded('inference.profiles')) {
    for (const [name, entry] of Object.entries(nestedGet(settingsState.config, 'inference.profiles') || {})) {
      const model = nestedGet(entry, 'model');
      if (typeof model !== 'string' || !model.trim()) {
        errors.push({ key: `inference.profiles.${name}.model`, message: 'model is required' });
        markRowInvalid(`inference.profiles.${name}.model`, 'model is required');
      }
      for (const setting of [
        'temperature',
        'top_p',
        'top_k',
        'min_p',
        'presence_penalty',
        'frequency_penalty',
        'repetition_penalty',
      ]) {
        const v = nestedGet(entry, setting);
        if (v === undefined) continue;
        if (typeof v !== 'number' || !Number.isFinite(v) || v < 0) {
          errors.push({ key: `inference.profiles.${name}.${setting}`, message: 'must be a number >= 0' });
          markRowInvalid(`inference.profiles.${name}.${setting}`, 'must be a number >= 0');
        }
      }
    }
  }
  if (!collectionExcluded('sandbox.profiles')) {
    for (const [name, entry] of Object.entries(nestedGet(settingsState.config, 'sandbox.profiles') || {})) {
      for (const [member, min] of Object.entries(INT_MEMBER_MIN)) {
        const v = nestedGet(entry, member);
        if (v === undefined) continue;
        if (!Number.isInteger(v) || v < min) {
          errors.push({ key: `sandbox.profiles.${name}.${member}`, message: `must be an integer >= ${min}` });
          markRowInvalid(`sandbox.profiles.${name}.${member}`, `must be an integer >= ${min}`);
        }
      }
      const vol = nestedGet(entry, 'volume');
      if (vol !== undefined) {
        if (!Array.isArray(vol) || vol.some((v) => typeof v !== 'string' || !VOLUME_RE.test(v))) {
          errors.push({ key: `sandbox.profiles.${name}.volume`, message: 'entries must match /path[:ro]' });
          markRowInvalid(`sandbox.profiles.${name}.volume`, 'entries must match /path[:ro]');
        }
      }
      const env = nestedGet(entry, 'environment');
      if (env !== undefined) {
        if (typeof env !== 'object' || env === null || Array.isArray(env)) {
          errors.push({ key: `sandbox.profiles.${name}.environment`, message: 'must be KEY=VALUE pairs' });
          markRowInvalid(`sandbox.profiles.${name}.environment`, 'must be KEY=VALUE pairs');
        } else {
          for (const k of Object.keys(env)) {
            if (!ENV_NAME_RE.test(k)) {
              errors.push({ key: `sandbox.profiles.${name}.environment`, message: `invalid environment key ${k}` });
              markRowInvalid(`sandbox.profiles.${name}.environment`, `invalid environment key ${k}`);
              break;
            }
          }
        }
      }
    }
  }
  if (!collectionExcluded('agent.cloud.custom.providers')) {
    for (const [id, provider] of Object.entries(
      nestedGet(settingsState.config, 'agent.cloud.custom.providers') || {},
    )) {
      const baseErr = !PROVIDER_ID_RE.test(id) ? "id must contain only letters, digits, '_' or '-'" : null;
      if (baseErr) errors.push({ key: `agent.cloud.custom.providers.${id}`, message: baseErr });
      const protocol = nestedGet(provider, 'protocol');
      if (protocol !== undefined && !MODEL_PROTOCOLS.includes(protocol)) {
        errors.push({ key: `agent.cloud.custom.providers.${id}.protocol`, message: 'unsupported protocol' });
      }
      const discover = nestedGet(provider, 'discover_models');
      if (discover !== undefined && typeof discover !== 'boolean') {
        errors.push({ key: `agent.cloud.custom.providers.${id}.discover_models`, message: 'must be a boolean' });
        markRowInvalid(`agent.cloud.custom.providers.${id}.discover_models`, 'must be a boolean');
      }
      const apiKey = nestedGet(provider, 'api_key');
      const apiErr = validateApiKeyClient(apiKey);
      if (apiErr) {
        errors.push({ key: `agent.cloud.custom.providers.${id}.api_key`, message: apiErr });
        markRowInvalid(`agent.cloud.custom.providers.${id}.api_key`, apiErr);
      }
      const models = nestedGet(provider, 'models');
      if (models !== undefined) {
        if (!Array.isArray(models)) {
          errors.push({ key: `agent.cloud.custom.providers.${id}.models`, message: 'must be a list' });
        } else {
          const seen = new Set();
          models.forEach((m, i) => {
            const idm = m && typeof m.id === 'string' ? m.id.trim() : '';
            if (!idm)
              errors.push({ key: `agent.cloud.custom.providers.${id}.models`, message: `models[${i}].id is required` });
            else if (seen.has(idm))
              errors.push({ key: `agent.cloud.custom.providers.${id}.models`, message: `duplicate model id ${idm}` });
            seen.add(idm);
            if (
              m &&
              m.context_window !== undefined &&
              !CONTEXT_RE.test(String(m.context_window)) &&
              !Number.isInteger(m.context_window)
            ) {
              errors.push({
                key: `agent.cloud.custom.providers.${id}.models`,
                message: `models[${i}].context_window must be a token size`,
              });
            }
            if (
              m &&
              m.max_output_tokens !== undefined &&
              !CONTEXT_RE.test(String(m.max_output_tokens)) &&
              !Number.isInteger(m.max_output_tokens)
            ) {
              errors.push({
                key: `agent.cloud.custom.providers.${id}.models`,
                message: `models[${i}].max_output_tokens must be a token size`,
              });
            }
            if (m && m.protocol !== undefined && !MODEL_PROTOCOLS.includes(m.protocol)) {
              errors.push({
                key: `agent.cloud.custom.providers.${id}.models`,
                message: `models[${i}].protocol must be one of the supported protocols`,
              });
            }
          });
        }
      }
    }
  }
  if (!projectMode || includeKeyChecked('agent.cloud.custom.api_key')) {
    const rootApiKey = nestedGet(settingsState.config, 'agent.cloud.custom.api_key');
    const rootApiErr = validateApiKeyClient(rootApiKey);
    if (rootApiErr) {
      errors.push({ key: 'agent.cloud.custom.api_key', message: rootApiErr });
      markRowInvalid('agent.cloud.custom.api_key', rootApiErr);
    }
  }
  // custom keys: lint only the ones being submitted
  const customSelected = (entry) => {
    if (!projectMode) return true;
    const row = settingsPanels.querySelector(`.custom-row[data-key="${CSS.escape(entry.key)}"]`);
    const box = row ? row.querySelector('.include-key.custom-include') : null;
    return !box || box.checked;
  };
  for (const entry of settingsState.custom) {
    if (!customSelected(entry)) continue;
    if (!entry.key.trim()) errors.push({ key: 'custom_keys', message: 'custom key must not be empty' });
  }
  return errors;
}

function validateApiKeyClient(apiKey) {
  if (apiKey === undefined) return null;
  if (typeof apiKey !== 'object' || apiKey === null || Array.isArray(apiKey)) return 'api_key must be an object';
  if (apiKey.source === 'environment') {
    if (!ENV_NAME_RE.test(apiKey.name || '')) return 'environment name must match /^[A-Za-z_][A-Za-z0-9_]*$/';
    return null;
  }
  if (apiKey.source === 'keychain') {
    if (!(typeof apiKey.service === 'string' && apiKey.service.trim())) return 'keychain service must be non-empty';
    if (!(typeof apiKey.account === 'string' && apiKey.account.trim())) return 'keychain account must be non-empty';
    return null;
  }
  return "api_key.source must be 'environment' or 'keychain'";
}

function fieldForRow(key, row) {
  const inMemberRow = row.classList.contains('member-row');
  if (inMemberRow) {
    // member rows: prefix.member -> find collection by prefix
    for (const c of settingsState.schema.collections) {
      if (key.startsWith(c.prefix + '.')) {
        const memberKey = key
          .slice(c.prefix.length + 2)
          .split('.')
          .pop();
        for (const m of c.members) if (m.key === memberKey) return m;
      }
    }
    return null;
  }
  for (const group of settingsState.schema.groups) {
    for (const f of group.fields) if (f.key === key) return f;
  }
  return null;
}

function validateControl(field, ctrl, key) {
  if (!field) return null;
  if (field.widget === 'int' || field.widget === 'float') {
    const v = ctrl.value.trim();
    if (v === '') return null; // unset
    const re = field.widget === 'int' ? INT_RE : FLOAT_RE;
    if (!re.test(v)) return field.widget === 'int' ? 'must be an integer' : 'must be a number';
    const parsed = field.widget === 'int' ? parseInt(v, 10) : parseFloat(v);
    if (!Number.isFinite(parsed)) return 'must be a number';
    if (field.minimum !== null && field.minimum !== undefined && parsed < field.minimum)
      return `must be >= ${field.minimum}`;
    if (field.maximum !== null && field.maximum !== undefined && parsed > field.maximum)
      return `must be <= ${field.maximum}`;
    return null;
  }
  if (field.widget === 'context') {
    const v = ctrl.value.trim();
    if (v === '') return null;
    if (!CONTEXT_RE.test(v)) return 'must be a positive integer or k/m size';
    return null;
  }
  if (field.widget === 'api_key') {
    const raw = nestedGet(settingsState.config, key);
    return validateApiKeyClient(raw);
  }
  if (field.widget === 'string_list') {
    const raw = nestedGet(settingsState.config, key);
    if (raw === undefined) return null;
    if (!Array.isArray(raw)) return 'must be a list of strings';
    if (raw.some((v) => typeof v !== 'string' || !v.trim())) return 'entries must be non-empty strings';
    return null;
  }
  return null;
}

function markRowInvalid(key, message) {
  const row = settingsPanels.querySelector(`[data-key="${CSS.escape(key)}"]`);
  if (!row) return;
  const err = row.querySelector('.field-error');
  const ctrl = row.querySelector('input:not(.include-key), select, textarea');
  if (err) err.textContent = message;
  if (ctrl) ctrl.classList.add('invalid');
}

/* --- save flow --- */

settingsForm.addEventListener('submit', async (ev) => {
  ev.preventDefault();
  if (!settingsState) return;
  const isProject = settingsState.mode === 'project';
  const base = isProject
    ? `/api/project-config?project=${encodeURIComponent(settingsState.project)}`
    : '/api/global-config';
  clearFieldErrors();
  const errors = validateSettingsClient();
  setErrorsSummary(errors);
  if (errors.length) {
    const first = errors[0];
    markRowInvalid(first.key, first.message);
    focusFirstError();
    return;
  }
  // drop entries with empty yaml (meaning: delete the key)
  let customKeys = settingsState.custom
    .map((e) => ({ key: e.key.trim(), yaml: e.yaml }))
    .filter((e) => e.yaml.trim() !== '');
  if (isProject) {
    customKeys = customKeys.filter((e) => {
      const row = settingsPanels.querySelector(`.custom-row[data-key="${CSS.escape(e.key)}"]`);
      const box = row ? row.querySelector('.include-key.custom-include') : null;
      return !box || box.checked;
    });
  }
  const configPayload = isProject ? selectedProjectConfig(settingsState) : settingsState.config;
  // Clear may have removed every override; the user explicitly asked for deletion,
  // so send an explicit delete request instead of silently leaving a stale file.
  const wantDelete =
    isProject && Object.keys(configPayload).length === 0 && customKeys.length === 0 && settingsState.cleared;
  if (isProject && Object.keys(configPayload).length === 0 && customKeys.length === 0 && !settingsState.cleared) {
    // Empty selection: leave .arkai.yaml untouched, close silently.
    settingsDialog.close();
    settingsState = null;
    return;
  }
  const payload = {
    hash: settingsState.hash,
    config: configPayload,
    custom_keys: customKeys,
    ...(wantDelete ? { delete: true } : {}),
  };
  settingsSave.disabled = true;
  try {
    const { res, body } = await apiCall(base, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (res.status === 200) {
      const wrote = !body || body.written !== false;
      const label = isProject ? 'Project' : 'Global';
      settingsDialog.close();
      settingsState = null;
      if (body && body.deleted) showToast('.arkai.yaml deleted');
      else if (wrote) showToast(`${label} configuration saved`);
      return;
    }
    settingsSave.disabled = false;
    if (res.status === 409) {
      setBanner('The file changed on disk since you opened this dialog. Save refused.', true, true);
      return;
    }
    if (res.status === 422 && body) {
      const errs = Array.isArray(body.errors) ? body.errors : [{ key: '', message: body.error || 'save refused' }];
      setErrorsSummary(errs);
      for (const e of errs) {
        if (!e.key) continue;
        if (setFieldError(e.key, e.message)) continue;
        // indexed model keys: strip [i].member suffix to land on the models row
        const modelsRow = e.key.replace(/\[\d+\](\.[^.]+)?$/, '');
        setFieldError(modelsRow, e.message);
      }
      focusFirstError();
      return;
    }
    const label = isProject ? 'project' : 'global';
    setBanner((body && body.error) || `failed to save ${label} configuration (${res.status})`, true);
  } catch (err) {
    settingsSave.disabled = false;
    const label = isProject ? 'project' : 'global';
    setBanner(`failed to save ${label} configuration: ${err}`, true);
  }
});

projectConfigBtn.addEventListener('click', () => {
  openSettingsDialog({ mode: 'project', project: projectInput.value.trim() });
});

settingsCancel.addEventListener('click', () => {
  settingsDialog.close();
  settingsState = null;
});
settingsClose.addEventListener('click', () => {
  settingsDialog.close();
  settingsState = null;
});
settingsDialog.addEventListener('close', () => {
  settingsState = null;
});
settingsBtn.addEventListener('click', () => openSettings());
helpBtn.addEventListener('click', () => helpDialog.showModal());
helpClose.addEventListener('click', () => helpDialog.close());
helpDismiss.addEventListener('click', () => helpDialog.close());
