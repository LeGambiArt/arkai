import assert from 'node:assert/strict';

import { Given, When, Then } from '@cucumber/cucumber';

import { flushAsync } from './js_support/world.js';

const FIELD_KEYS = {
  'Inference:Port': 'inference.port',
};

function fieldKey(group, label) {
  const key = FIELD_KEYS[`${group}:${label}`];
  if (!key) {
    throw new Error(`Unknown field "${label}" in group "${group}". Add it to FIELD_KEYS in gui_js_steps.js.`);
  }
  return key;
}

function globalConfigWithPort(port) {
  return {
    config: { inference: { port } },
    hash: 'hash-1',
    path: '/Home/User/.config/arkai/arkai.yaml',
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

function setNativeValue(input, value) {
  const proto = input.ownerDocument.defaultView.HTMLInputElement.prototype;
  const descriptor = Object.getOwnPropertyDescriptor(proto, 'value');
  descriptor.set.call(input, value);
}

Given('the GUI page is loaded with a global configuration where inference.port is {int}', async function (port) {
  this.globalConfig = globalConfigWithPort(port);
  await this.load();
});

Given('the GUI page is loaded with one running session', async function () {
  await this.load({
    sessions: [
      {
        id: 'session-1',
        kind: 'agent',
        status: 'running',
        workspace: 'tok-default',
        project: '/home/me/project',
        agent: 'opencode',
      },
    ],
  });
});

Given('the GUI page is loaded with no sessions', async function () {
  await this.load({ sessions: [] });
});

When('I press Ctrl+Alt+T', async function () {
  this.window.dispatchEvent(
    new this.window.KeyboardEvent('keydown', {
      key: 't',
      ctrlKey: true,
      altKey: true,
      bubbles: true,
      cancelable: true,
    }),
  );
  await flushAsync(10);
});

When('I press Ctrl+Alt+T with the Settings dialog open', async function () {
  this.document.getElementById('settings-btn').click();
  await flushAsync(10);
  assert.equal(this.document.getElementById('settings-dialog').open, true, 'settings dialog is open');
  this.window.dispatchEvent(
    new this.window.KeyboardEvent('keydown', {
      key: 't',
      ctrlKey: true,
      altKey: true,
      bubbles: true,
      cancelable: true,
    }),
  );
  await flushAsync(10);
});

Given('the GUI page is loaded at a URL with auth token {string}', async function (token) {
  await this.load({ url: `http://127.0.0.1:8765/?workspace=tok-default#token=${token}` });
});

When('the GUI renames the workspace to {string}', async function (name) {
  this.document.getElementById('workspace-name').click();
  await flushAsync(10);
  const input = this.document.getElementById('workspace-input');
  setNativeValue(input, name);
  const form = this.document.getElementById('workspace-form');
  form.dispatchEvent(new this.window.Event('submit', { bubbles: true, cancelable: true }));
  await flushAsync(10);
});

function headerValue(request, name) {
  const wanted = name.toLowerCase();
  const found = Object.keys(request.headers).find((key) => key.toLowerCase() === wanted);
  return found ? request.headers[found] : undefined;
}

Then('the workspace rename request carries the token header {string}', function (token) {
  const rename = this.httpRequests.find((req) => req.method === 'PUT' && req.path === '/api/workspaces');
  assert.ok(rename, 'workspace rename request exists');
  assert.equal(headerValue(rename, 'X-Arkai-Token'), token);
});

Then('the workspace rename request carries no token header', function () {
  const rename = this.httpRequests.find((req) => req.method === 'PUT' && req.path === '/api/workspaces');
  assert.ok(rename, 'workspace rename request exists');
  assert.equal(headerValue(rename, 'X-Arkai-Token'), undefined);
});

Then('the browser address bar contains no token fragment', function () {
  assert.equal(this.window.location.hash, '');
  assert.equal(this.window.location.href.includes('#token='), false);
});

Then('the token is stored in sessionStorage', function () {
  assert.equal(this.window.sessionStorage.getItem('arkai-token'), 'tok-from-url');
});

Given('the GUI page is loaded with workspace {string} and token {string}', async function (name, token) {
  await this.load({ workspaceName: name, workspaceToken: token });
  assert.equal(
    this.document.getElementById('workspace-name').textContent.trim(),
    name,
    'workspace button shows the loaded workspace name',
  );
});

Given('the next PUT {string} responds with status {int}', function (path, status) {
  if (path !== '/api/global-config') {
    throw new Error(`Unsupported stubbed PUT route: ${path}`);
  }
  this.nextGlobalConfigPutResponse = {
    status,
    body: { error: 'file changed on disk; reload and re-apply your edits' },
  };
});

When('I open the Settings dialog', async function () {
  this.document.getElementById('settings-btn').click();
  await flushAsync(10);
  assert.equal(this.document.getElementById('settings-dialog').open, true, 'settings dialog is open');
});

When('I set the {string} field in the {string} group to {string}', function (label, group, value) {
  const key = fieldKey(group, label);
  const row = this.document.querySelector(`#settings-panels .field-row[data-key="${key}"]`);
  assert.ok(row, `field row for ${key} exists`);
  const input = row.querySelector('input');
  assert.ok(input, `input for ${key} exists`);
  setNativeValue(input, value);
  input.dispatchEvent(new this.window.Event('input', { bubbles: true }));
});

When('I save the settings', async function () {
  const form = this.document.getElementById('settings-form');
  form.requestSubmit();
  await flushAsync(10);
});

When('I open the rename workspace dialog', async function () {
  this.document.getElementById('workspace-name').click();
  await flushAsync(5);
  assert.equal(this.document.getElementById('workspace-dialog').open, true, 'workspace dialog is open');
});

When('I enter {string} in the workspace name field', function (value) {
  const input = this.document.getElementById('workspace-input');
  setNativeValue(input, value);
  input.dispatchEvent(new this.window.Event('input', { bubbles: true }));
});

When('I submit the workspace rename', async function () {
  this.document.getElementById('workspace-form').requestSubmit();
  await flushAsync(10);
});

When('the GUI renders markdown:', function (docString) {
  this.markdownElement = this.renderMarkdown(docString);
});

Then('the settings dialog is closed', function () {
  assert.equal(this.document.getElementById('settings-dialog').open, false);
});

Then('the settings dialog remains open', function () {
  assert.equal(this.document.getElementById('settings-dialog').open, true);
});

Then('the PUT {string} payload has inference.port {int}', function (path, expectedPort) {
  const last = this.lastRequest('PUT', path);
  assert.ok(last, `a PUT request was made to ${path}`);
  assert.equal(last.body?.config?.inference?.port, expectedPort);
  assert.equal(last.body?.hash, 'hash-1');
});

Then('no PUT request is made to {string}', function (path) {
  assert.equal(this.requests('PUT', path).length, 0);
});

Then('the field row for {string} shows the error {string}', function (key, message) {
  const row = this.document.querySelector(`#settings-panels .field-row[data-key="${key}"]`);
  assert.ok(row, `field row for ${key} exists`);
  const error = row.querySelector('.field-error');
  assert.ok(error.textContent.includes(message), `field error contains "${message}" (got "${error.textContent}")`);
  const input = row.querySelector('input:not(.include-key), select, textarea');
  assert.ok(input.classList.contains('invalid'), 'control has the invalid class');
  const summary = this.document.getElementById('settings-errors');
  assert.equal(summary.hidden, false, 'error summary is visible');
  assert.ok(summary.textContent.includes(message), 'error summary contains the message');
});

Then('the settings banner contains {string}', function (text) {
  const banner = this.document.getElementById('settings-banner');
  assert.equal(banner.hidden, false, 'banner is visible');
  assert.ok(banner.textContent.includes(text), `banner contains "${text}" (got "${banner.textContent}")`);
});

Then('the Save button is enabled again', function () {
  assert.equal(this.document.getElementById('settings-save').disabled, false);
});

Then('a toast shows {string}', function (text) {
  const toast = this.document.getElementById('toast');
  assert.ok(toast.textContent.includes(text), `toast shows "${text}" (got "${toast.textContent}")`);
});

Then('the markdown output does not contain an {string} element', function (tag) {
  assert.equal(this.markdownElement.querySelector(tag), null, `markdown output has no <${tag}> element`);
});

Then('the markdown output contains {string}', function (text) {
  assert.ok(
    this.markdownElement.innerHTML.includes(text),
    `markdown output contains "${text}" (got "${this.markdownElement.innerHTML}")`,
  );
});

Then('the markdown output contains no link with an href starting with {string}', function (prefix) {
  for (const a of this.markdownElement.querySelectorAll('a')) {
    assert.ok(!a.getAttribute('href')?.startsWith(prefix), `link href does not start with "${prefix}"`);
  }
});

Then('the markdown link has href {string}', function (href) {
  const link = this.markdownElement.querySelector('a');
  assert.ok(link, 'markdown link exists');
  assert.equal(link.getAttribute('href'), href);
});

Then('the markdown link has target {string}', function (target) {
  const link = this.markdownElement.querySelector('a');
  assert.ok(link, 'markdown link exists');
  assert.equal(link.getAttribute('target'), target);
});

Then('the markdown link rel contains {string} and {string}', function (first, second) {
  const link = this.markdownElement.querySelector('a');
  assert.ok(link, 'markdown link exists');
  const rel = link.getAttribute('rel') || '';
  assert.ok(rel.includes(first), `rel contains "${first}" (got "${rel}")`);
  assert.ok(rel.includes(second), `rel contains "${second}" (got "${rel}")`);
});

Then('a PUT request is made to {string} with token {string} and name {string}', function (path, token, name) {
  const last = this.lastRequest('PUT', path);
  assert.ok(last, `a PUT request was made to ${path}`);
  assert.deepEqual({ token: last.body?.token, name: last.body?.name }, { token, name });
});

Then('a terminal pane opens in the session tile', function () {
  const pane = this.document.querySelector('.pane-terminal');
  assert.ok(pane, 'a terminal pane exists');
  assert.ok(pane.querySelector('.pane-title')?.textContent.includes('Terminal'), 'terminal pane is labelled');
});

Then('no POST request is made to {string}', function (path) {
  assert.equal(this.requests('POST', path).length, 0);
});

Then('a POST request is made to {string} with kind {string} and parent {string}', function (path, kind, parent) {
  const last = this.lastRequest('POST', path);
  assert.ok(last, `a POST request was made to ${path}`);
  assert.equal(last.body?.kind, kind);
  assert.equal(last.body?.parent, parent);
});

Then('the workspace button shows {string}', function (name) {
  assert.equal(this.document.getElementById('workspace-name').textContent.trim(), name);
});

When('I open the help dialog', async function () {
  this.document.getElementById('help-btn').click();
  await flushAsync(5);
  assert.equal(this.document.getElementById('help-dialog').open, true, 'help dialog is open');
});

When('I close the help dialog', async function () {
  this.document.getElementById('help-dismiss').click();
  await flushAsync(5);
});

Then('the help dialog is closed', function () {
  assert.equal(this.document.getElementById('help-dialog').open, false);
});

Then('the help dialog lists the keyboard shortcuts', function () {
  const text = this.document.getElementById('help-dialog').textContent;
  for (const combo of ['Ctrl+Alt+Arrow', 'Ctrl+Alt+[', 'Ctrl+Alt+]', 'Ctrl+Alt+T', 'Esc']) {
    assert.ok(text.includes(combo), `help dialog mentions ${combo}`);
  }
});

Then('the help dialog describes what the GUI offers', function () {
  const text = this.document.getElementById('help-dialog').textContent;
  for (const item of ['New session', 'New prompt', 'Workspaces', 'Settings', 'Terminal']) {
    assert.ok(text.includes(item), `help dialog describes ${item}`);
  }
});
