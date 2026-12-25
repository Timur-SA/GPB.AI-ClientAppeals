const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

test('statistics errors are shown only with metrics and preserve the last successful figures', () => {
  const noop = () => {};
  const element = () => ({
    textContent: '', hidden: false, dataset: {}, classList: { toggle: noop },
  });
  const elements = new Map();
  function get(selector) {
    if (!elements.has(selector)) elements.set(selector, element());
    return elements.get(selector);
  }
  const metrics = get('#metrics');
  metrics.hidden = true;
  let html = '', metricRenders = 0, adaptations = 0, listSerializations = 0;
  Object.defineProperty(metrics, 'innerHTML', {
    get: () => html,
    set(value) {
      html = value;
      metricRenders++;
      if (value.includes('id="metrics-status"')) {
        elements.set('#metrics-status', { ...element(), hidden: true });
      }
    },
  });
  const listeners = {};
  let navClick;
  get('.nav').addEventListener = (_, handler) => { navClick = handler; };
  const messages = [];
  const parent = { postMessage: message => messages.push(message) };
  const source = fs.readFileSync(path.join(__dirname, '../assets/cabinet.js'), 'utf8');
  vm.runInNewContext(source, {
    document: {
      body: element(), addEventListener: noop,
      querySelector: selector => selector === '#time' ? null : get(selector),
      querySelectorAll: () => [],
    },
    location: { hash: '#tickets' },
    history: { pushState: noop },
    parent, scrollTo: noop, clearTimeout: noop, setInterval: noop,
    JSON: {
      stringify(value) {
        if (typeof value?.[0] === 'boolean' && Array.isArray(value[3])) listSerializations++;
        return JSON.stringify(value);
      },
    },
    ResizeObserver: class { observe() {} },
    addEventListener: (type, handler) => { listeners[type] = handler; },
  });

  function render(stats, version, error, sendQueue = true) {
    listeners.message({
      source: parent,
      data: {
        type: 'streamlit:render',
        args: {
          role: 'operator', results: [], clients: {}, error: null, evaluation: null,
          data_version: 'queue-ok', stats_version: version, stats_error: error,
          ...(sendQueue ? { data: { tickets: [], open_total: 0, archive_total: 0 } } : {}),
          ...(stats === undefined ? {} : { stats }),
        },
      },
    });
  }
  function openMetrics() {
    navClick({
      preventDefault: noop,
      target: { closest: () => ({ getAttribute: () => '#metrics' }) },
    });
  }

  render(undefined, 'old-iframe-version', null, false);
  assert.equal(messages.at(-1).value.versions.data, null);
  assert.equal(messages.at(-1).value.versions.stats, null);
  render(null, null, 'HTTP 503');
  assert.equal(messages.at(-1).value.versions.data, 'queue-ok');
  assert.equal(get('#note').hidden, true);
  assert.equal(metricRenders, 0);
  openMetrics();
  assert.match(get('#metrics-status').textContent, /Метрики недоступны/);
  assert.doesNotMatch(html, /Всего обращений/);

  render([], 'empty-stats', null);
  assert.match(html, /Всего обращений<\/dt><dd>0<\/dd>/);
  assert.equal(get('#metrics-status').hidden, true);

  const stats = [{ created_at: new Date().toISOString(), route: 'l2', open: true }];
  stats.map = callback => { adaptations++; return Array.prototype.map.call(stats, callback); };
  render(stats, 'nonempty-stats', null);
  assert.match(html, /Всего обращений<\/dt><dd>1<\/dd>/);
  const rendersAfterSuccess = metricRenders;

  render(undefined, 'nonempty-stats', 'HTTP 503', false);
  assert.match(get('#metrics-status').textContent, /Показаны последние полученные данные/);
  assert.match(html, /Всего обращений<\/dt><dd>1<\/dd>/);
  render(undefined, 'nonempty-stats', null, false);
  assert.equal(get('#metrics-status').hidden, true);
  assert.equal(adaptations, 1);
  assert.equal(metricRenders, rendersAfterSuccess);
  navClick({
    preventDefault: noop,
    target: { closest: () => ({ getAttribute: () => '#tickets' }) },
  });
  const before = listSerializations;
  assert.ok(before > 0);
  render(undefined, 'nonempty-stats', null, false);
  assert.equal(listSerializations, before);
});
