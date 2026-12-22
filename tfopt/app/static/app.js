// TFOpt app: plain JavaScript, no build step (as KinOpt's kinopt-app). Every request carries the session token.
'use strict';

const TOKEN = new URLSearchParams(location.search).get('token') || '';
const STEPS = ['inputs', 'validation', 'configuration', 'run', 'results'];
const ROLES = ['input1', 'input3', 'network'];
const OPTIONAL = ['ids'];
const REQUIRED = ['time_unit', 'value_type'];
const DECLARATIONS = [...REQUIRED, 'baseline'];
const CHOICES = { time_unit: ['min', 's', 'h'], value_type: ['linear_fc', 'log2_fc', 'intensity', 'log2_intensity'] };
const LABELS = {
  time_unit: 'Time unit', value_type: 'Kind of value', baseline: 'Baseline (intensities only)',
  method: 'Solver', n_starts: 'Starts', prediction_transform: 'Prediction transform', loss_type: 'Loss',
  lower_bound: 'β lower bound', upper_bound: 'β upper bound', tf_protein_source: 'TF protein source',
  ms_alignment: 'MS alignment', jitter_scale: 'Jitter of the starts', start_seed: 'Seed of the starting values',
  seed: 'First multistart seed', p_random: 'Share of uniform starts', maxiter: 'Iteration cap',
  tol: 'Solver tolerance', n_jobs: 'Parallel workers (-1: all cores)', threads_per_worker: 'Threads per worker',
  allow_nonsmooth: 'Allow quasi-Newton on nonsmooth losses', feasibility_tol: 'Feasibility tolerance',
  acceptance_tol: 'Acceptance tolerance', plots: 'Plots', fit_analysis: 'Fit analysis',
  report: 'HTML report and folders', fill_gaps: 'Fill gaps in TF series',
};
const HELP = {
  time_unit: 'unit of the time columns: min, s or h; required. Per file: input1=min, input3=h',
  value_type: 'linear_fc, log2_fc, intensity or log2_intensity; required. Per file: input1=log2_fc, input3=linear_fc',
  baseline: 'reference time of an intensity, in the unit of its file',
  method: 'scipy-slsqp: exact constraints (default); the others are JAXopt methods',
  n_starts: 'starts of the multistart; the best accepted one is kept',
  prediction_transform: 'clip = max(0, x) (default); none = x; softplus = log(1 + exp(x))',
  tf_protein_source: 'protein_then_mrna (default): the TF protein row, else its mRNA, else its sites alone; legacy_first_site: control only',
  ms_alignment: 'by_time (default): input1 aligned to the RNA times by time; legacy_position: control only',
  loss_type: '5 (elastic net) is the default objective',
  fill_gaps: 'yes: a missing protein or site value between two measured times is interpolated; no (default): the series is left out',
};
const TABLES = [
  ['metrics', 'Objective and metrics'], ['convergence', 'Convergence'], ['multistart', 'Starts'],
  ['constraint_checks', 'Constraint checks'], ['alpha', 'α (TF → target)'], ['beta', 'β (TF and sites)'],
  ['tf_sources', 'TF sources'], ['kkt_conditions', 'KKT'], ['kkt_multipliers', 'KKT multipliers'],
  ['prediction_check', 'Negative predictions'],
];

const state = { step: 'inputs', uploaded: {}, validated: false, defaults: null, loaded: {}, settings: {},
  run: null, runState: null, results: null, table: 'metrics', timer: null };

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

function el(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') e.className = v;
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else if (v !== null && v !== undefined && v !== false) e.setAttribute(k, v === true ? '' : v);
  }
  for (const c of children.flat()) e.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return e;
}

async function api(path, { method = 'GET', body = null, raw = null } = {}) {
  const headers = { 'X-TFOpt-Token': TOKEN };
  let payload = null;
  if (raw !== null) payload = raw;
  else if (body !== null) { headers['Content-Type'] = 'application/json'; payload = JSON.stringify(body); }
  const r = await fetch(path, { method, headers, body: payload });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || `${r.status} ${r.statusText}`);
  return data;
}

function msg(target, kind, text) {
  const box = $(target);
  box.replaceChildren(text ? el('div', { class: `msg ${kind}`, role: kind === 'error' ? 'alert' : 'status' }, text) : '');
}

function fmt(v) {
  if (v === null || v === undefined) return 'null';
  if (typeof v === 'number') {
    if (Number.isInteger(v)) return String(v);
    const a = Math.abs(v);
    return a !== 0 && (a < 1e-3 || a >= 1e6) ? v.toExponential(4) : v.toPrecision(6).replace(/\.?0+$/, '');
  }
  if (typeof v === 'boolean') return v ? 'yes' : 'no';
  return String(v);
}

function table(columns, rows) {
  const head = el('tr', {}, columns.map((c) => el('th', { scope: 'col' }, c)));
  const body = rows.map((r) => el('tr', {}, r.map((v) => el('td', {
    class: v === null ? 'null' : typeof v === 'number' ? 'num' : '' }, fmt(v)))));
  return el('div', { class: 'tbl-wrap' }, el('table', { class: 'data' }, el('thead', {}, head), el('tbody', {}, body)));
}

function stats(target, pairs) {
  $(target).replaceChildren(...pairs.map(([k, v]) => el('div', { class: 'stat' }, el('div', { class: 'k' }, k),
    el('div', { class: 'v' }, typeof v === 'string' ? v : fmt(v)))));
}

const inputsReady = () => state.uploaded.study || ROLES.every((r) => state.uploaded[r]);
const declared = () => state.uploaded.study || REQUIRED.every((g) => String(state.settings[g] || '').trim() !== '');

// ------------------------------------------------------------------------------------------------ steps

function reachable(step) {
  switch (step) {
    case 'inputs': return true;
    case 'validation': return inputsReady() && declared();
    case 'configuration': return state.validated;
    case 'run': return state.run !== null;
    case 'results': return state.runState === 'done';
    default: return false;
  }
}

function go(step) {
  if (!reachable(step)) return;
  state.step = step;
  for (const s of $$('[data-panel]')) s.hidden = s.dataset.panel !== step;
  if (step === 'configuration') renderConfig();
  if (step === 'inputs') renderDeclarations();
  renderSteps();
  if (step === 'results') loadResults();
}

function renderSteps() {
  for (const b of $$('#steps button')) {
    const s = b.dataset.step;
    b.disabled = !reachable(s);
    b.classList.toggle('current', s === state.step);
    b.classList.toggle('complete', STEPS.indexOf(s) < STEPS.indexOf(state.step) && reachable(s));
    if (s === state.step) b.setAttribute('aria-current', 'step'); else b.removeAttribute('aria-current');
  }
  $('#to-validation').disabled = !(inputsReady() && declared());
}

// ----------------------------------------------------------------------------------------------- inputs

function markUploaded(role, path, text) {
  state.uploaded[role] = path;
  $(`[data-status="${role}"]`).textContent = text;
  $(`#drop-${role}`).classList.add('has');
}

function applyLoaded(settings) {
  state.loaded = { ...settings };
  state.settings = { ...structuredClone(state.defaults.values), ...structuredClone(settings) };
  $('#condition').value = state.settings.condition || '';
  renderDeclarations();
  renderConfig();
}

// A study folder replaces the separate files, and a separate file replaces the study folder.
function clearOther(role) {
  const others = role === 'study' ? [...ROLES, ...OPTIONAL, 'config'] : role === 'config' ? [] : ['study'];
  for (const r of others) {
    delete state.uploaded[r];
    $(`[data-status="${r}"]`).textContent = '';
    $(`#drop-${r}`).classList.remove('has');
  }
}

async function upload(input) {
  const role = input.dataset.role;
  const file = input.files[0];
  const status = $(`[data-status="${role}"]`);
  if (!file) return;
  state.validated = false;
  status.textContent = `uploading ${file.name} …`;
  try {
    const r = await api(`/api/upload?role=${role}&filename=${encodeURIComponent(file.name)}`,
      { method: 'POST', raw: file });
    clearOther(role);
    markUploaded(role, r.path, `${file.name} → ${r.path} (${r.bytes.toLocaleString()} bytes)`);
    if (r.settings || role === 'study') applyLoaded(r.settings || {});
    msg('#inputs-msg', r.settings ? 'ok' : '', r.settings ? 'Settings read.' : '');
  } catch (e) {
    delete state.uploaded[role];
    status.textContent = '';
    $(`#drop-${role}`).classList.remove('has');
    msg('#inputs-msg', 'error', `${role}: ${e.message}`);
  }
  renderSteps();
}

async function useExample(files) {
  state.validated = false;
  try {
    const r = await api('/api/example', { method: 'POST', body: { files } });
    clearOther('study');
    clearOther('input1');
    for (const role of Object.keys(r.files)) markUploaded(role, r.files[role], `example → ${r.files[role]}`);
    applyLoaded(r.settings);
    msg('#inputs-msg', 'ok', 'The example inputs and its settings are loaded.');
  } catch (e) {
    msg('#inputs-msg', 'error', e.message);
  }
  renderSteps();
}

function gridText(v) { return Array.isArray(v) ? v.join(', ') : ''; }

function renderDeclarations() {
  if (!state.defaults) return;
  $('#declarations').replaceChildren(...DECLARATIONS.flatMap((name) => {
    const required = REQUIRED.includes(name);
    const input = el('input', { name, type: 'text', value: state.settings[name] ?? '', list: `choices-${name}`,
      placeholder: required ? CHOICES[name].join(', ') : 'e.g. 0', 'aria-required': String(required) });
    input.addEventListener('input', () => {
      state.settings[name] = input.value.trim();
      state.validated = false;
      renderSteps();
    });
    const label = el('label', {}, LABELS[name], input, el('span', { class: 'hint' }, HELP[name]));
    return required ? [label, el('datalist', { id: `choices-${name}` }, CHOICES[name].map((c) => el('option', { value: c })))]
      : [label];
  }));
}

// ------------------------------------------------------------------------------------------- validation

function body() {
  return { inputs: { ...state.uploaded }, settings: changedSettings() };
}

async function validate() {
  msg('#validation-msg', '', '');
  state.validated = false;
  $('#coverage').replaceChildren(); $('#checks').replaceChildren(); $('#skipped-card').hidden = true;
  try {
    const r = await api('/api/validate', { method: 'POST', body: body() });
    const c = r.coverage;
    stats('#coverage', [
      ['Targets to fit', `${fmt(c.targets_used)} of ${fmt(c.targets)}`], ['TFs', c.tfs],
      ['TFs: protein row', c.tfs_protein], ['TFs: mRNA', c.tfs_mrna], ['TFs: first site', c.tfs_first_site],
      ['TFs: sites only', c.tfs_sites],
      ['TFs excluded', c.tfs_excluded], ['TF → target edges', `${fmt(c.edges_used)} of ${fmt(c.edges)}`],
      ['input1 rows', c.input1_rows], ['input3 rows', c.input3_rows], ['network edges', c.input4_rows],
    ]);
    const idx = Object.fromEntries(r.checks.columns.map((n, i) => [n, i]));
    $('#checks').replaceChildren(table(['Status', 'Check', 'Count', 'Detail'],
      r.checks.rows.map((x) => [x[idx.status], x[idx.check], x[idx.count], x[idx.detail]])));
    for (const td of $$('#checks tbody tr td:first-child')) {
      const s = td.textContent; td.replaceChildren(el('span', { class: `badge ${s}` }, s));
    }
    if (r.skipped.rows.length) {
      $('#skipped').replaceChildren(table(r.skipped.columns, r.skipped.rows));
      $('#skipped-card').hidden = false;
    }
    state.validated = r.ok;
    if (r.ok) msg('#validation-msg', 'ok', 'The inputs pass every check (warnings are listed above).');
    else msg('#validation-msg', 'error', 'Fix the errors above (files or declarations) and check again.');
  } catch (e) {
    msg('#validation-msg', 'error', e.message);
  }
  $('#to-configuration').disabled = !state.validated;
  renderSteps();
}

// ---------------------------------------------------------------------------------------- configuration

function field(name) {
  const d = state.defaults;
  const value = state.settings[name];
  const choices = d.choices[name];
  const labels = (d.choice_labels || {})[name] || {};
  let input;
  if (choices) {
    input = el('select', { name }, choices.map((c) => el('option', { value: c, selected: c === value },
      labels[c] !== undefined ? `${c}: ${labels[c]}` : c)));
  } else if (typeof d.values[name] === 'boolean') {
    input = el('select', { name }, el('option', { value: 'true', selected: value }, 'yes'),
      el('option', { value: 'false', selected: !value }, 'no'));
  } else if (Array.isArray(d.values[name])) {
    input = el('input', { name, type: 'text', value: gridText(value), 'aria-required': 'true' });
  } else {
    input = el('input', { name, type: 'number', value, step: Number.isInteger(d.values[name]) ? '1' : 'any' });
  }
  input.addEventListener('change', () => readField(name, input));
  const req = (d.required || []).includes(name) ? el('span', { class: 'req', title: 'required' }, ' *') : '';
  return el('label', {}, el('span', {}, LABELS[name] || name, req), input, HELP[name] ? el('span', { class: 'hint' }, HELP[name]) : '');
}

function readField(name, input) {
  const def = state.defaults.values[name];
  const raw = input.value;
  if (typeof def === 'boolean') state.settings[name] = raw === 'true';
  else if (Array.isArray(def)) state.settings[name] = parseGrid(raw) || [];
  else if (typeof def === 'number') state.settings[name] = Number(raw);
  else state.settings[name] = raw;
}

function renderConfig() {
  const d = state.defaults;
  if (!d) return;
  $('#basic').replaceChildren(...d.basic.map(field));
  $('#advanced').replaceChildren(...d.advanced.map(field));
}

function changedSettings() {
  const out = {};
  for (const [k, v] of Object.entries(state.settings)) {
    if (JSON.stringify(v) !== JSON.stringify(state.defaults.values[k])) out[k] = v;
  }
  return out;
}

// ------------------------------------------------------------------------------------------------- run

async function start() {
  msg('#config-msg', '', '');
  try {
    const r = await api('/api/run', { method: 'POST', body: body() });
    state.run = r.run;
    state.runState = 'running';
    state.results = null;
    $('#run-lead').replaceChildren('Run ', el('code', {}, r.run), ' writes to ', el('code', {}, `runs/${r.run}/`), '.');
    msg('#run-msg', '', '');
    go('run');
    poll();
  } catch (e) {
    msg('#config-msg', 'error', e.message);
  }
}

async function poll() {
  clearTimeout(state.timer);
  if (!state.run) return;
  try {
    const s = await api(`/api/run/status?run=${encodeURIComponent(state.run)}`);
    state.runState = s.state;
    $('#run-state').className = `badge ${s.state}`;
    $('#run-state').textContent = s.state;
    $('#run-chip').replaceChildren(el('span', { class: `badge ${s.state}` }, `${s.run}: ${s.state}`));
    $('#run-progress-text').textContent = `${s.done} of ${s.total} starts finished · ${fmt(s.elapsed_s)} s`;
    $('#run-best').textContent = s.best === null ? '' : `best objective so far ${fmt(s.best)}`;
    $('#run-bar').style.width = `${s.total ? (100 * s.done) / s.total : 0}%`;
    const log = $('#log');
    const atEnd = log.scrollTop + log.clientHeight >= log.scrollHeight - 4;
    log.textContent = s.log.join('\n');
    if (atEnd) log.scrollTop = log.scrollHeight;
    $('#cancel').disabled = s.state !== 'running';
    $('#to-results').disabled = s.state !== 'done';
    if (s.state === 'failed') msg('#run-msg', 'error', s.error || 'The run failed.');
    if (s.state === 'cancelled') msg('#run-msg', 'warning', 'The run was cancelled.');
    if (s.state === 'done') {
      const verdict = s.accepted ? 'accepted' : s.success ? 'converged and feasible, but NOT accepted' : 'NOT successful';
      msg('#run-msg', s.accepted ? 'ok' : 'warning', `Finished: selected start ${s.selected_start}, ${verdict}.`);
    }
    renderSteps();
    if (s.state === 'running') state.timer = setTimeout(poll, 1000);
  } catch (e) {
    msg('#run-msg', 'error', e.message);
    state.timer = setTimeout(poll, 3000);
  }
}

async function cancel() {
  $('#cancel').disabled = true;
  try { await api('/api/run/cancel', { method: 'POST', body: { run: state.run } }); } catch (e) { msg('#run-msg', 'error', e.message); }
  poll();
}

// --------------------------------------------------------------------------------------------- results

async function loadResults() {
  if (!state.results) {
    try {
      state.results = await api(`/api/results?run=${encodeURIComponent(state.run)}`);
    } catch (e) {
      $('#results-lead').textContent = e.message;
      return;
    }
  }
  const r = state.results;
  const s = r.summary;
  $('#results-lead').replaceChildren('Run ', el('code', {}, r.run), `, selected start ${s.selected_start} (`,
    s.accepted ? 'accepted' : 'NOT accepted', ').');
  const src = s.tf_sources || {};
  stats('#summary', [
    [`Objective (loss ${fmt(s.loss_type)})`, s.objective], ['SSE', s.SSE], ['R²', s['R^2']],
    ['Converged (success)', s.success], ['Constraint violation', s.constraint_violation], ['Accepted', s.accepted],
    ['Starts succeeded', `${fmt(s.starts_success)} of ${fmt(s.starts)}`],
    ['Starts feasible', `${fmt(s.starts_feasible)} of ${fmt(s.starts)}`],
    ['Starts accepted', `${fmt(s.starts_accepted)} of ${fmt(s.starts)}`],
    ['Constraint checks passed', `${fmt(s.constraint_checks_passed)} of ${fmt(s.constraint_checks)}`],
    ['KKT conditions passed', `${fmt(s.kkt_passed)} of ${fmt(s.kkt_conditions)}`],
    ['TF sources', Object.entries(src).map(([k, v]) => `${k} ${fmt(v)}`).join(' · ') || 'null'],
    ['Targets with a negative prediction', s.negative_prediction_targets],
  ]);
  if (r.bundle) {
    const dl = $('#download');
    dl.href = `/api/bundle?run=${encodeURIComponent(r.run)}&token=${encodeURIComponent(TOKEN)}`;
    dl.textContent = `Download ${r.bundle}`;
    $('#download-row').hidden = false;
    $('#bundle-hint').replaceChildren('The bundle (', el('code', {}, '.tfopt.zip'), ') holds the run\'s tables, ' +
      'workbook, inputs, resolved configuration and logs; check it with ', el('code', {}, 'tfopt bundle --check'), '.');
  } else {
    $('#download-row').hidden = true;
    $('#bundle-hint').replaceChildren('No run bundle was written; the results are in ', el('code', {}, `runs/${r.run}/`),
      ' in the working folder.');
  }
  $('#tabs').replaceChildren(...TABLES.filter(([n]) => r.tables[n]).map(([n, label]) => el('button', {
    type: 'button', role: 'tab', 'aria-selected': n === state.table ? 'true' : 'false',
    onclick: () => { state.table = n; loadResults(); } }, label)));
  const t = r.tables[state.table];
  $('#table').replaceChildren(t ? table(t.columns, t.rows) : '');
}

// ------------------------------------------------------------------------------------------------- init

async function init() {
  const saved = localStorage.getItem('tfopt-theme');
  if (saved) document.documentElement.dataset.theme = saved;
  $('#theme').addEventListener('click', () => {
    const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = next;
    localStorage.setItem('tfopt-theme', next);
  });
  for (const b of $$('#steps button')) b.addEventListener('click', () => go(b.dataset.step));
  for (const b of $$('[data-goto]')) b.addEventListener('click', () => go(b.dataset.goto));
  for (const i of $$('input[type=file]')) i.addEventListener('change', () => upload(i));
  $('#example').addEventListener('click', () => useExample(false));
  $('#example-files').addEventListener('click', () => useExample(true));
  $('#condition').addEventListener('input', (e) => {
    state.settings.condition = e.target.value.trim(); state.validated = false; renderSteps();
  });
  $('#to-validation').addEventListener('click', () => { go('validation'); validate(); });
  $('#to-configuration').addEventListener('click', () => go('configuration'));
  $('#reset').addEventListener('click', () => { applyLoaded(state.loaded); });
  $('#start').addEventListener('click', start);
  $('#cancel').addEventListener('click', cancel);
  $('#to-results').addEventListener('click', () => go('results'));
  try {
    const s = await api('/api/state');
    $('#workdir').textContent = s.workdir;
    state.defaults = s.defaults;
    state.settings = structuredClone(s.defaults.values);
    for (const f of s.files) {
      const role = f.replace(/^inputs\//, '').replace(/\.(csv|toml)$/, '');
      if (ROLES.includes(role) || OPTIONAL.includes(role)) markUploaded(role, f, `${f} (already in the working folder)`);
      else if (role === 'config') $('[data-status="config"]').textContent = `${f} is in the working folder; upload it again to load its settings`;
    }
    renderDeclarations();
    renderConfig();
  } catch (e) {
    msg('#inputs-msg', 'error', e.message);
  }
  go('inputs');
}

document.addEventListener('DOMContentLoaded', init);
