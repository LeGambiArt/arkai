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
let activeId = null;
function setActive(id) {
  if (activeId === id) return;
  for (const [sid, s] of sessions) s.tile.classList.toggle('active', sid === id);
  activeId = id;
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

// Squarified binary-space-partition: always tile the container exactly,
// splitting the rectangle of the tile with the best aspect ratio (lowest waste).
function layoutBSP() {
  const tiles = [...tilesEl.children];
  const n = tiles.length;
  if (n === 0) return;
  const rect = { x: 0, y: 0, w: tilesEl.clientWidth, h: tilesEl.clientHeight };
  const pad = GAP;
  // usable inner area (tiles positioned within padding)
  const W = Math.max(0, rect.w - pad * 2);
  const H = Math.max(0, rect.h - pad * 2);
  if (n === 1) {
    place(tiles[0], pad, pad, W, H);
    return;
  }
  // Start with one rectangle, then repeatedly split the rectangle
  // with the largest area in half along its longer axis until each rect holds one tile.
  let rects = [{ x: pad, y: pad, w: W, h: H }];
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
    place(tiles[i], rects[i].x + GAP / 2, rects[i].y + GAP / 2, Math.max(0, rects[i].w - GAP), Math.max(0, rects[i].h - GAP));
  }
}

function place(tile, x, y, w, h) {
  tile.style.left = `${x}px`;
  tile.style.top = `${y}px`;
  tile.style.width = `${w}px`;
  tile.style.height = `${h}px`;
}

function updateGrid() {
  layoutBSP();
}

window.addEventListener('resize', () => layoutBSP());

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
