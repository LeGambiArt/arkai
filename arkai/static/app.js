/* Arkai GUI frontend */
'use strict';

const token = new URLSearchParams(location.search).get('token') || '';
history.replaceState(null, '', location.pathname);

const tilesEl = document.getElementById('tiles');
const connEl = document.getElementById('conn');
const dialog = document.getElementById('new-session-dialog');
const form = document.getElementById('new-session-form');
const projectInput = document.getElementById('ns-project');
const agentSelect = document.getElementById('ns-agent');
const nameInput = document.getElementById('ns-name');
const configBox = document.getElementById('ns-config');
const startBtn = document.getElementById('ns-start');
const cancelBtn = document.getElementById('ns-cancel');
const browseBtn = document.getElementById('ns-browse');
const newBtn = document.getElementById('new-session-btn');
const tileTemplate = document.getElementById('tile-template');

const sessions = new Map(); // id -> {tile, term, fitAddon, eventSource, status}
const dockState = new Map(); // sessionId -> 'left' | 'right' | 'top' | 'bottom'; insertion order = dock order per edge
let activeId = null;
function setActive(id) {
  if (activeId === id) return;
  for (const [sid, s] of sessions) s.tile.classList.toggle('active', sid === id);
  activeId = id;
}

// Ctrl+Alt+Arrow is ours by definition (macOS swallows plain Ctrl+Arrow; GNOME
// swallows Ctrl+Alt, see docs). Shift/Meta variants stay with xterm.
function isNavCombo(e) {
  return ['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(e.key)
    && e.ctrlKey && e.altKey && !e.shiftKey && !e.metaKey;
}

// Last pointer position in viewport CSS coordinates, refreshed by pointermove. We do NOT
// use screenX/screenY here: their multi-monitor coordinate conventions differ across
// browsers on macOS, and mixing them with Quartz coordinates teleported the pointer to
// the wrong display. The warp translates the OS cursor by the same viewport delta, which
// is convention-free. Scroll/resize invalidates the pointer→viewport mapping: without a
// fresh pointermove we no longer know where the pointer is, so the warp is skipped
// (keyboard focus still moves).
let lastPointerPos = null;
window.addEventListener('pointermove', (e) => { lastPointerPos = { x: e.clientX, y: e.clientY }; }, true);
window.addEventListener('scroll', () => { lastPointerPos = null; }, true);
window.addEventListener('resize', () => { lastPointerPos = null; });

// Directional tile navigation: direction from top-left corners (per spec), nearest by
// primary-axis distance with secondary-axis penalty; pointer warps to the new tile's center.
const ARROW_DIRS = {
  ArrowRight: { sign: 'x', primary: 1, secondary: 'y' },
  ArrowLeft:  { sign: 'x', primary: -1, secondary: 'y' },
  ArrowDown:  { sign: 'y', primary: 1, secondary: 'x' },
  ArrowUp:    { sign: 'y', primary: -1, secondary: 'x' },
};
function navigateToTile(key) {
  const cur = activeId ? sessions.get(activeId) : null;
  const tiles = [...tilesEl.querySelectorAll('.tile')];
  if (!cur || tiles.length < 2) return;
  const curRect = cur.tile.getBoundingClientRect();
  const d = ARROW_DIRS[key];
  let best = null, bestScore = Infinity;
  for (const tile of tiles) {
    if (tile === cur.tile) continue;
    const r = tile.getBoundingClientRect();
    const primary = d.sign === 'x' ? r.left - curRect.left : r.top - curRect.top;
    if (d.primary > 0 ? primary <= 1 : primary >= -1) continue; // must lie strictly in that direction
    const secondary = d.sign === 'x' ? r.top - curRect.top : r.left - curRect.left;
    const score = Math.abs(primary) + 2 * Math.abs(secondary);
    if (score < bestScore) { bestScore = score; best = tile; } // strict < keeps DOM order on ties
  }
  if (!best) return; // grid edge: no-op (key already swallowed by preventDefault)
  const id = best.dataset.sessionId;
  setActive(id);
  const entry = sessions.get(id);
  if (entry && entry.term) entry.term.focus();
  if (!lastPointerPos) return; // pointer position unknown (page hasn't seen it move): focus moved, pointer stays
  // Warp the OS pointer to the target's center. Send a viewport-relative DELTA from the
  // last known pointer position: translating by the same offset on every platform avoids
  // relying on screenX/screenY conventions (they differ across browsers on macOS
  // multi-monitor setups and were warping the pointer to the wrong display).
  const r = best.getBoundingClientRect();
  const center = { x: r.left + r.width / 2, y: r.top + r.height / 2 };
  const dx = center.x - lastPointerPos.x;
  const dy = center.y - lastPointerPos.y;
  fetch(api('/api/mouse/warp'), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ dx, dy, scale: window.devicePixelRatio || 1 }),
  }).then((res) => {
    if (res.ok) lastPointerPos = center;
  }).catch(() => console.warn('mouse warp failed: pointer left in place'));
}

// Capture-phase delegation on the grid: runs before any target handler can
// stopPropagation, covers mouse trips and keyboard focus alike.
function tileIdFromEvent(e) {
  const t = e.target && e.target.closest ? e.target.closest('.tile') : null;
  return t ? t.dataset.sessionId : null;
}
['pointerdown', 'mousedown', 'focusin'].forEach((type) => {
  tilesEl.addEventListener(type, (e) => {
    const id = tileIdFromEvent(e);
    if (id) setActive(id);
  }, true);
});

// Focus follows mouse: pointer entering a tile makes it active and focuses its terminal.
tilesEl.addEventListener('pointerover', (e) => {
  const tile = e.target && e.target.closest ? e.target.closest('.tile') : null;
  if (!tile) return;
  if (e.relatedTarget && tile.contains(e.relatedTarget)) return; // moving inside the tile
  if (drag) return; // never change focus mid-drag (ghost is pointer-events:none)
  const id = tile.dataset.sessionId;
  setActive(id);
  const entry = sessions.get(id);
  if (entry && entry.term) entry.term.focus();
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
  let best = null, bestDist = Infinity;
  for (const edge of ['left', 'right', 'top', 'bottom']) {
    if (dists[edge] < bestDist) { bestDist = dists[edge]; best = edge; }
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
  drag = { id: tile.dataset.sessionId, tile, pointerId: e.pointerId, startX: e.clientX, startY: e.clientY, active: false, candidate: null };
});

window.addEventListener('pointermove', (e) => {
  if (!drag || e.pointerId !== drag.pointerId) return;
  if (!drag.active) {
    const dx = e.clientX - drag.startX, dy = e.clientY - drag.startY;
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
  if (e.key === 'Escape' && drag) { endDrag(false); return; }
  if (!isNavCombo(e)) return;       // Ctrl+Alt only
  if (drag) return;                 // never navigate mid-drag
  if (dialog && dialog.open) return; // modal open: let native control handle it
  e.preventDefault();               // swallow combo so nothing else sees it
  e.stopPropagation();
  navigateToTile(e.key);
});

function api(path) {
  const sep = path.includes('?') ? '&' : '?';
  return `${path}${sep}token=${encodeURIComponent(token)}`;
}

async function fetchJSON(path, options) {
  const res = await fetch(api(path), options);
  let body = null;
  try { body = await res.json(); } catch (_) { /* no body */ }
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

// Squarified binary-space-partition inside `rect`: split the rectangle of the
// tile with the best aspect ratio (lowest waste) until each rect holds one tile.
// Assigns cells to `tiles` (DOM order) and writes them into `assign`.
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
    let idx = 0, best = -1;
    for (let i = 0; i < rects.length; i++) {
      const a = rects[i].w * rects[i].h;
      if (a > best) { best = a; idx = i; }
    }
    const r = rects.splice(idx, 1)[0];
    if (r.w >= r.h) {
      const half = r.w / 2;
      rects.push({ x: r.x, y: r.y, w: half, h: r.h });
      rects.push({ x: r.x + half, y: r.y, w: r.w - half, h: r.h });
    } else {
      const half = r.h / 2;
      rects.push({ x: r.x, y: r.y, w: r.w, h: half });
      rects.push({ x: r.x, y: r.y + half, w: r.w, h: r.h - half });
    }
  }
  // Keep tile DOM (creation) order; sort rects row-major so tiles appear in order
  rects.sort((a, b) => (a.y - b.y) || (a.x - b.x));
  for (let i = 0; i < n; i++) {
    assign.set(tiles[i], rects[i]);
  }
}

// Compute the outer cell rect for every tile given the dock map.
// Docked tiles occupy their edge strip (half the usable area across the edge
// axis); undocked tiles BSP-tile the remainder. Returns Map(tile -> {x, y, w, h}).
function computeAssignments(tiles, docks) {
  const assign = new Map();
  const u = {
    x: GAP,
    y: GAP,
    w: Math.max(0, tilesEl.clientWidth - 2 * GAP),
    h: Math.max(0, tilesEl.clientHeight - 2 * GAP),
  };
  const left = [], right = [], top = [], bottom = [], undocked = [];
  for (const tile of tiles) {
    const edge = docks.get(tile.dataset.sessionId);
    if (edge === 'left') left.push(tile);
    else if (edge === 'right') right.push(tile);
    else if (edge === 'top') top.push(tile);
    else if (edge === 'bottom') bottom.push(tile);
    else undocked.push(tile);
  }
  const needBand = undocked.length > 0 || left.length > 0 || right.length > 0;
  const needCenter = undocked.length > 0;
  // Top/bottom strips span the full usable width.
  let topH = top.length ? u.h / 2 : 0;
  let bottomH = bottom.length ? u.h / 2 : 0;
  if (top.length && bottom.length && needBand) {
    topH = bottomH = Math.max(0, (u.h - Math.min(160, u.h * 0.25)) / 2);
  }
  const bandY = u.y + topH;
  const bandH = Math.max(0, u.h - topH - bottomH);
  // Left/right strips live inside the band, resolving corners.
  let leftW = left.length ? u.w / 2 : 0;
  let rightW = right.length ? u.w / 2 : 0;
  if (left.length && right.length && needCenter) {
    leftW = rightW = Math.max(0, (u.w - Math.min(200, u.w * 0.25)) / 2);
  }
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

function resetDialog() {
  projectInput.value = '';
  nameInput.value = '';
  agentSelect.innerHTML = '';
  agentSelect.disabled = true;
  configBox.textContent = 'Enter a project path to detect configuration.';
  configBox.classList.remove('error');
  configOk = false;
  startBtn.disabled = true;
}

function showConfigError(msg) {
  configBox.textContent = msg;
  configBox.classList.add('error');
  agentSelect.innerHTML = '';
  agentSelect.disabled = true;
  configOk = false;
  startBtn.disabled = true;
}

async function loadConfig() {
  const project = projectInput.value.trim();
  if (!project) { resetDialog(); return; }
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
    agentSelect.innerHTML = '';
    for (const agent of body.valid_agents) {
      const opt = document.createElement('option');
      opt.value = agent;
      opt.textContent = agent;
      if (agent === body.default_agent) opt.selected = true;
      agentSelect.appendChild(opt);
    }
    agentSelect.disabled = false;
    configOk = true;
    startBtn.disabled = false;
  } catch (err) {
    if (seq !== configSeq) return;
    showConfigError(`config lookup failed: ${err}`);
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
});
cancelBtn.addEventListener('click', () => dialog.close());

form.addEventListener('submit', async (ev) => {
  ev.preventDefault();
  if (!configOk) return;
  startBtn.disabled = true;
  try {
    const { res, body } = await fetchJSON('/api/sessions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        project: projectInput.value.trim(),
        agent: agentSelect.value,
        name: nameInput.value.trim(),
      }),
    });
    if (!res.ok) {
      showConfigError((body && body.error) || `failed to start session (${res.status})`);
      startBtn.disabled = false;
      return;
    }
    dialog.close();
    createTile(body);
  } catch (err) {
    showConfigError(`failed to start session: ${err}`);
    startBtn.disabled = false;
  }
});

/* ---------- tiles ---------- */

function basename(p) {
  const parts = String(p).split('/').filter(Boolean);
  return parts.length ? parts[parts.length - 1] : p;
}

function disposeTile(entry) {
  if (entry.resizeObserver) entry.resizeObserver.disconnect();
  if (entry.windowResize) window.removeEventListener('resize', entry.windowResize);
  if (entry.eventSource) entry.eventSource.close();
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

function setStatus(entry, status) {
  entry.status = status;
  const pill = entry.tile.querySelector('.pill');
  pill.textContent = status;
  pill.className = `pill pill-${status}`;
  if (status !== 'running') {
    entry.tile.classList.add('read-only');
    entry.term.options.disableStdin = true;
    // A terminated session's tile is disposed rather than kept read-only.
    disposeTile(entry);
  }
}

function createTile(session) {
  const frag = tileTemplate.content.cloneNode(true);
  const tile = frag.querySelector('.tile');
  tile.dataset.sessionId = session.id;
  tile.querySelector('.tile-title').textContent = basename(session.project);
  tile.querySelector('.tile-title').title = session.project;
  tile.querySelector('.tile-agent').textContent = session.agent + (session.name ? ` · ${session.name}` : '');
  const body = tile.querySelector('.tile-body');
  const termHost = document.createElement('div');
  termHost.className = 'term-host';
  body.appendChild(termHost);
  tilesEl.appendChild(tile);
  updateGrid();

  const term = new Terminal({
    fontFamily: 'Menlo, Monaco, "Courier New", monospace',
    fontSize: 16,
    cursorBlink: true,
    allowProposedApi: true,
  });
  const fitAddon = new FitAddon.FitAddon();
  term.loadAddon(fitAddon);
  term.open(termHost);
  // Decline our nav combo before xterm processes/cancels it, so the keydown
  // reaches the window-level listener (xterm would otherwise stopPropagation).
  term.attachCustomKeyEventHandler((e) => !(e.type === 'keydown' && isNavCombo(e)));
  try { fitAddon.fit(); } catch (_) { /* not laid out yet */ }

  const entry = { tile, term, fitAddon, status: 'running', eventSource: null, lastCols: term.cols, lastRows: term.rows };
  sessions.set(session.id, entry);
  if (activeId === null) setActive(session.id); else tile.classList.remove('active');

  const es = new EventSource(api(`/api/sessions/${session.id}/events`));
  entry.eventSource = es;
  es.addEventListener('output', (e) => {
    try { term.write(JSON.parse(e.data).data); } catch (_) { /* ignore malformed frame */ }
  });
  es.addEventListener('exit', (e) => {
    let code = null;
    try { code = JSON.parse(e.data).code; } catch (_) { /* ignore */ }
    term.write(`\r\n\x1b[2m[process exited code ${code}]\x1b[0m\r\n`);
    if (entry.status !== 'closed') setStatus(entry, 'exited');
    es.close();
  });
  es.onerror = () => {
    if (entry.status === 'running') setConn(false);
  };

  term.onData((data) => {
    if (entry.status !== 'running') return;
    fetch(api(`/api/sessions/${session.id}/input`), { method: 'POST', body: data }).catch(() => setConn(false));
  });

  const sendResize = () => {
    try { fitAddon.fit(); } catch (_) { return; }
    if (term.cols !== entry.lastCols || term.rows !== entry.lastRows) {
      entry.lastCols = term.cols;
      entry.lastRows = term.rows;
      fetch(api(`/api/sessions/${session.id}/resize`), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ cols: term.cols, rows: term.rows }),
      }).catch(() => {});
    }
  };
  const ro = new ResizeObserver(() => sendResize());
  ro.observe(termHost);
  window.addEventListener('resize', sendResize);
  entry.resizeObserver = ro;
  entry.windowResize = sendResize;
  // initial resize after layout
  requestAnimationFrame(sendResize);

  tile.querySelector('.tile-close').addEventListener('click', async () => {
    if (!confirm(`Close session for ${basename(session.project)}? The agent process will be terminated.`)) return;
    let closed = false;
    try {
      const res = await fetch(api(`/api/sessions/${session.id}/close`), { method: 'POST' });
      closed = res.ok;
    } catch (_) { /* server unreachable */ }
    if (!closed) {
      term.write('\r\n\x1b[2m[close failed; session still running]\x1b[0m\r\n');
      return;
    }
    term.write('\r\n\x1b[2m[session closed]\x1b[0m\r\n');
    setStatus(entry, 'closed');
  });
}

/* ---------- reconnect: rebuild tiles from server state ---------- */

async function restoreSessions() {
  try {
    const { res, body } = await fetchJSON('/api/sessions');
    if (!res.ok) return;
    for (const s of body.sessions) {
      if (s.status !== 'running') continue; // terminated sessions leave no tile behind
      if (!sessions.has(s.id)) {
        createTile(s);
      } else {
        const entry = sessions.get(s.id);
        if (s.status !== entry.status) setStatus(entry, s.status);
      }
    }
  } catch (_) { /* ignore */ }
}

pollHealth();
restoreSessions();
