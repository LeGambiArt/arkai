import fs from 'node:fs';

import { World } from '@cucumber/cucumber';
import { JSDOM } from 'jsdom';
import createDOMPurify from 'dompurify';
import MarkdownIt from 'markdown-it';

import { indexHtmlPath, appJsPath } from './paths.js';

const GLOBAL_CONFIG_PATH = '/Home/User/.config/arkai/arkai.yaml';

function defaultGlobalConfig(port) {
  return {
    config: { inference: { port } },
    hash: 'hash-1',
    path: GLOBAL_CONFIG_PATH,
    custom_keys: [],
    schema: {
      groups: [
        {
          name: 'Inference',
          fields: [
            {
              key: 'inference.port',
              label: 'Port',
              kind: 'int',
              minimum: 1024,
              maximum: 65535,
              default: 8765,
              widget: 'int',
            },
          ],
        },
      ],
      collections: [],
    },
  };
}

export async function flushAsync(rounds = 10) {
  for (let i = 0; i < rounds; i++) {
    await new Promise((resolve) => setImmediate(resolve));
  }
}

export class GuiWorld extends World {
  constructor(options) {
    super(options);
    this.httpRequests = [];
    this.nextGlobalConfigPutResponse = null;
    this.currentWorkspace = { name: 'Workspace', token: 'tok-default' };
    this.sessionFixtures = [];
    this.terminalSeq = 0;
    this.globalConfig = defaultGlobalConfig(9000);
    this.dom = null;
    this.window = null;
    this.document = null;
    this.markdownElement = null;
  }

  async load({ workspaceName = 'Workspace', workspaceToken = 'tok-default', globalConfig, sessions, url } = {}) {
    this.currentWorkspace = { name: workspaceName, token: workspaceToken };
    this.sessionFixtures = sessions ?? [];
    this.terminalSeq = 0;
    this.globalConfig = globalConfig ?? defaultGlobalConfig(9000);
    this.httpRequests = [];
    this.nextGlobalConfigPutResponse = null;

    const html = fs.readFileSync(indexHtmlPath, 'utf8');
    const appSource = fs.readFileSync(appJsPath, 'utf8');

    this.dom = new JSDOM(html, {
      url: url || 'http://127.0.0.1:8765/',
      runScripts: 'dangerously',
      pretendToBeVisual: true,
      beforeParse: (window) => {
        if (!window.CSS) {
          window.CSS = {};
        }
        if (typeof window.CSS.escape !== 'function') {
          window.CSS.escape = (value) => String(value).replace(/[^a-zA-Z0-9_-]/g, (ch) => `\\${ch}`);
        }
        if (!window.matchMedia) {
          window.matchMedia = (query) => ({
            matches: false,
            media: query,
            addEventListener() {},
            removeEventListener() {},
            addListener() {},
            removeListener() {},
          });
        }
        window.fetch = (path, options) => this.handleFetch(path, options);
        window.Terminal = class Terminal {
          constructor() {
            this.cols = 80;
            this.rows = 24;
            this.options = {};
          }
          loadAddon() {}
          open() {}
          attachCustomKeyEventHandler() {}
          onData() {}
          write() {}
          focus() {}
        };
        window.FitAddon = {
          FitAddon: class FitAddon {
            fit() {}
          },
        };
        window.DOMPurify = createDOMPurify(window);
        window.markdownit = (options) => new MarkdownIt(options);
        window.EventSource = class EventSource {
          constructor() {
            this.onerror = null;
          }
          addEventListener() {}
          close() {}
        };
        window.ResizeObserver = class ResizeObserver {
          observe() {}
          unobserve() {}
          disconnect() {}
        };
        if (!window.scrollTo) window.scrollTo = () => {};
        if (window.Element?.prototype && !window.Element.prototype.scrollIntoView) {
          window.Element.prototype.scrollIntoView = function scrollIntoView() {};
        }
        if (window.HTMLDialogElement?.prototype) {
          if (!window.HTMLDialogElement.prototype.showModal) {
            window.HTMLDialogElement.prototype.showModal = function showModal() {
              this.setAttribute('open', '');
            };
          }
          if (!window.HTMLDialogElement.prototype.close) {
            window.HTMLDialogElement.prototype.close = function close() {
              this.removeAttribute('open');
              this.dispatchEvent(new window.Event('close'));
            };
          }
        }
      },
    });

    const { document } = this.dom.window;
    const script = document.createElement('script');
    script.textContent = appSource;
    document.body.appendChild(script);

    await flushAsync(10);

    this.window = this.dom.window;
    this.document = document;
  }

  handleFetch(path, options = {}) {
    const method = (options.method || 'GET').toUpperCase();
    let body = null;
    if (typeof options.body === 'string') {
      try {
        body = JSON.parse(options.body);
      } catch {
        body = options.body;
      }
    }
    const headers = {};
    if (options.headers && typeof options.headers[Symbol.iterator] === 'function') {
      for (const [name, value] of options.headers) headers[name] = value;
    } else if (options.headers) {
      Object.assign(headers, options.headers);
    }
    this.httpRequests.push({ method, path, body, headers });

    const jsonResponse = (status, payload) =>
      new Response(JSON.stringify(payload), {
        status,
        headers: { 'Content-Type': 'application/json' },
      });

    if (path === '/api/health') return Promise.resolve(jsonResponse(200, { ok: true }));
    if (path === '/api/workspaces' && method === 'POST') {
      return Promise.resolve(
        jsonResponse(200, {
          workspace: {
            token: body?.token ?? this.currentWorkspace.token,
            name: body?.name ?? this.currentWorkspace.name,
          },
        }),
      );
    }
    if (path === '/api/workspaces' && method === 'GET') {
      return Promise.resolve(jsonResponse(200, { workspace: { ...this.currentWorkspace } }));
    }
    if (path === '/api/workspaces' && method === 'PUT') {
      const workspace = { token: body?.token, name: body?.name };
      this.currentWorkspace = { ...this.currentWorkspace, ...workspace };
      return Promise.resolve(jsonResponse(200, { workspace }));
    }
    if (path === '/api/sessions' && method === 'GET') {
      return Promise.resolve(jsonResponse(200, { sessions: this.sessionFixtures }));
    }
    if (path === '/api/sessions' && method === 'POST') {
      if (body?.kind === 'terminal') {
        const id = `terminal-${++this.terminalSeq}`;
        return Promise.resolve(
          jsonResponse(200, {
            id,
            kind: 'terminal',
            parent_id: body.parent,
            status: 'running',
            workspace: this.currentWorkspace.token,
          }),
        );
      }
      return Promise.resolve(jsonResponse(400, { error: 'unsupported session payload' }));
    }
    if (path === '/api/prompts' && method === 'GET') return Promise.resolve(jsonResponse(200, { runs: [] }));
    if (path === '/api/global-config' && method === 'GET') return Promise.resolve(jsonResponse(200, this.globalConfig));
    if (path === '/api/global-config' && method === 'PUT') {
      if (this.nextGlobalConfigPutResponse) {
        const next = this.nextGlobalConfigPutResponse;
        this.nextGlobalConfigPutResponse = null;
        return Promise.resolve(jsonResponse(next.status, next.body));
      }
      return Promise.resolve(jsonResponse(200, { path: GLOBAL_CONFIG_PATH, hash: 'hash-2', written: true }));
    }
    if (path === '/api/mouse/warp') return Promise.resolve(new Response(null, { status: 204 }));
    return Promise.resolve(jsonResponse(404, { error: 'not found' }));
  }

  requests(method, path) {
    return this.httpRequests.filter((req) => req.method === method && req.path === path);
  }

  lastRequest(method, path) {
    const matches = this.requests(method, path);
    return matches.length ? matches[matches.length - 1] : null;
  }

  putBodies(path) {
    return this.requests('PUT', path).map((req) => req.body);
  }

  renderMarkdown(text) {
    const el = this.document.createElement('div');
    this.document.body.appendChild(el);
    this.window.setMarkdown(el, text);
    return el;
  }

  async reset() {
    if (this.dom) {
      this.dom.window.close();
    }
    this.dom = null;
    this.window = null;
    this.document = null;
    this.markdownElement = null;
    this.httpRequests = [];
    this.nextGlobalConfigPutResponse = null;
  }
}
