import { count, fit, frame, limit, method, methods, sample, shares, votes } from './experiment.mjs';
import { color, errorPlot, masthead, nearestPoint, scatter, stepAt } from './plots.mjs';
import { example, reading } from './reading.mjs';

const $ = id => document.getElementById(id);
const plots = [$('left'), $('right')];
const pickers = [$('a'), $('b')];
const families = {
  clusters: { pair: ['kmeans', 'fcm'], size: 5 },
  maps: { pair: ['batchSom', method('stvq') ? 'stvq' : 'somOlp'], size: 5 },
};
const ranges = {
  m: ['Fuzzifier m', 1.1, 4, 0.1],
  tau: ['Temperature τ', 0.1, 4, 0.1],
  alpha: ['Distance ratio α', 1, 2, 0.05],
  delta: ['Radius δ', 0, 2, 0.05],
  sigma: ['Width σ', 0.1, 3, 0.05],
  lam: ['Temperature λ', 0.05, 2, 0.05],
  gamma: ['Grid penalty γ', 0, 2, 0.05],
};
let maps = false, active = families.clusters, step = Number($('iteration').value);
let seed = 12, points = sample($('dataset').value, seed), selection = null, timer = null;
let python = true, positions = false, runs = [], dataURL;

function selectOptions(picker, id) {
  picker.replaceChildren(...methods.filter(m => Boolean(m.map) === maps).map(m => new Option(m.name, m.id)));
  picker.value = id;
}

function family(useMaps, pair) {
  maps = useMaps;
  active = maps ? families.maps : families.clusters;
  if (pair) { active.pair = pair; active.params = null; }
  $('clusters').setAttribute('aria-pressed', !maps);
  $('maps').setAttribute('aria-pressed', maps);
  pickers.forEach((picker, i) => selectOptions(picker, active.pair[i]));
  configure();
}

function configure() {
  const settings = $('tuning');
  settings.replaceChildren();
  slider(settings, [maps ? 'Grid size' : 'Clusters k', maps ? 3 : 2, 8, 1], active.size, v => {
    active.size = v;
    compute();
  }, maps);
  const inputs = active.pair.map((id, i) => active.params?.[i] ?? { ...method(id).params });
  inputs.forEach((params, i) => {
    const id = active.pair[i];
    for (const [key, value] of Object.entries(params)) {
      if (key === 'seed') continue;
      const change = v => {
        params[key] = v;
        pause();
        if (key === 'continuous') runs[i].setContinuous(v);
        else runs[i] = fit(points, active.size, id, params);
        showCode();
        draw();
      };
      const prefix = active.pair[0] === active.pair[1] ? (i ? 'Right' : 'Left') : method(id).name;
      if (key === 'continuous') {
        checkbox(settings, prefix + ' continuous coordinates', value, v => {
          positions = true;
          $('positions').checked = true;
          change(v);
        });
      } else {
        const [name, ...bounds] = ranges[key];
        slider(settings, [prefix + ' · ' + name, ...bounds], value, change);
      }
    }
  });
  if (maps) checkbox(settings, 'Show embedding', positions, v => { positions = v; draw(); }).id = 'positions';
  active.params = inputs;
  compute();
}

function progress(input) {
  const pct = 100 * (input.valueAsNumber - Number(input.min)) / (input.max - input.min);
  input.style.setProperty('--progress', pct + '%');
}

function slider(parent, [name, min, max, tick], value, change, square = false) {
  const label = document.createElement('label');
  label.innerHTML = '<span>' + name + '<output></output></span><input type="range">';
  const input = label.querySelector('input');
  Object.assign(input, { min, max, step: tick, value });
  input.setAttribute('aria-label', name);
  const update = () => {
    label.querySelector('output').value = square ? input.value + ' × ' + input.value : input.value;
    progress(input);
  };
  input.oninput = () => { update(); change(input.valueAsNumber); };
  parent.append(label);
  update();
}

function checkbox(parent, name, value, change) {
  const label = document.createElement('label');
  label.className = 'check';
  label.innerHTML = '<input type="checkbox">' + name;
  const input = label.firstElementChild;
  input.checked = value;
  input.onchange = () => change(input.checked);
  parent.append(label);
  return input;
}

function compute() {
  pause();
  runs = active.pair.map((id, i) => fit(points, active.size, id, active.params[i]));
  if (dataURL) URL.revokeObjectURL(dataURL);
  const data = maps ? { X: points } : { X: points, init: runs[0].options.init };
  dataURL = URL.createObjectURL(new Blob([JSON.stringify(data)], { type: 'application/json' }));
  $('download').href = dataURL;
  showCode();
  draw();
}

function draw() {
  const embedding = maps && positions;
  const size = active.size;
  const legend = $('legend').children;
  const errors = [];
  runs.forEach((run, i) => {
    const title = method(run.id).name;
    const result = frame(run, step);
    const mse = result.mse.toFixed(4);
    const status = result.stopReason === 'tol' ? 'Settled at ' + result.nIter : '';
    scatter(plots[i], points, run, step, selection, embedding);
    const mode = embedding ? 'embedding' : maps ? 'prototype grid' : 'memberships and centers';
    plots[i].setAttribute('aria-label', title + ' ' + mode + '. Use left and right keys to select a point.');
    $(plots[i].id + '-note').innerHTML = 'Error <b>' + mse + '</b><small>' + status + '</small>';
    legend[i].textContent = title;
    errors.push(title + ' ' + mse);
  });
  errorPlot($('error'), runs, step);
  $('error').setAttribute('aria-label', 'Quantization error at step ' + step + '. ' + errors.join(', '));
  $('summary').textContent = count.toLocaleString('en') + ' points · ' +
    (maps ? size + ' × ' + size + (embedding ? ' embedding' : ' grid') : size + ' clusters');
  $('counter').innerHTML = 'Iteration <b>' + step + '</b> / ' + limit;
  $('iteration').value = step;
  progress($('iteration'));
  $('prev').disabled = step === 1;
  $('next').disabled = step === limit;
  inspect();
}

function inspect() {
  $('inspection').hidden = selection === null;
  if (selection === null) return;
  const point = points[selection].map(v => v.toFixed(2)).join(', ');
  $('inspection').querySelector('.point-title').innerHTML =
    '<strong>Point ' + (selection + 1) + '</strong><small>(' + point + ')</small>';
  const breakdown = $('inspection').querySelector('.breakdown');
  breakdown.replaceChildren();
  runs.forEach(run => {
    const result = frame(run, step);
    const row = shares(result, selection);
    const values = Array.from(row, (share, i) => ({ share, i })).filter(v => v.share > 0);
    const bar = document.createElement('div');
    bar.className = 'bar';
    for (const { share, i } of values) {
      const band = document.createElement('span');
      band.style.width = 100 * share + '%';
      band.style.background = color(i, active.size, maps);
      band.title = (maps ? 'Unit ' : 'Cluster ') + (i + 1) + ' · ' + (share * 100).toFixed(1) + '%';
      bar.append(band);
    }
    const box = document.createElement('div');
    box.append(method(run.id).name, bar);
    if (maps) {
      const index = result.labels[selection];
      const coordinates = result.embedding.data.slice(selection * 2, selection * 2 + 2);
      const pos = Array.from(coordinates, v => v.toFixed(2)).join(', ');
      box.append('Unit ' + (index + 1) + ' · ' + (row[index] * 100).toFixed(1) + '% · (' + pos + ')');
    } else {
      const labels = values.sort((a, b) => b.share - a.share).map(({ share, i }) =>
        'C' + (i + 1) + ' ' + (share * 100).toFixed(1) + '%');
      box.append(labels.join(' · '));
    }
    breakdown.append(box);
  });
}

function showCode() {
  $('python').setAttribute('aria-pressed', python);
  $('javascript').setAttribute('aria-pressed', !python);
  $('snippet-text').textContent = example(runs, active.size, python);
  const development = runs.some(r => ['rscm', 'rmcm2', 'stvq'].includes(r.id));
  $('version').hidden = !development;
  $('setup').textContent = development ? 'Development checkout' :
    python ? 'Python 3.12+ · pip install ubukit' : 'Node.js 22+ · npm install ubukit';
  $('copy-code').querySelector('span').textContent = 'Copy';
}

function playing(on) {
  const button = $('toggle');
  button.title = on ? 'Pause' : 'Play';
  button.setAttribute('aria-label', button.title);
  button.querySelector('use').setAttribute('href', on ? '#pause' : '#play');
}

function pause() {
  clearInterval(timer);
  timer = null;
  playing(false);
}

function move(value) {
  pause();
  step = value;
  draw();
}

function play() {
  pause();
  if (step === limit) move(1);
  playing(true);
  timer = setInterval(() => {
    step++;
    draw();
    if (step === limit) pause();
  }, 570 / Number($('speed').value));
}

function resample() {
  selection = null;
  points = sample($('dataset').value, seed);
  compute();
}

$('clusters').onclick = () => { if (maps) family(false); };
$('maps').onclick = () => { if (!maps) family(true); };
pickers.forEach((picker, i) => {
  picker.onchange = () => {
    active.pair[i] = picker.value;
    active.params[i] = null;
    configure();
  };
});
$('settings').onclick = () => {
  $('parameters').hidden = !$('parameters').hidden;
  $('settings').setAttribute('aria-expanded', !$('parameters').hidden);
};
$('dataset').onchange = resample;
$('resample').onclick = () => { seed++; resample(); };
$('defaults').onclick = () => {
  seed = 12;
  selection = null;
  positions = false;
  active.size = 5;
  active.params = null;
  points = sample($('dataset').value, seed);
  configure();
};
$('toggle').onclick = () => timer === null ? play() : pause();
$('prev').onclick = () => move(Math.max(1, step - 1));
$('next').onclick = () => move(Math.min(limit, step + 1));
$('rewind').onclick = () => move(1);
$('iteration').oninput = event => move(event.target.valueAsNumber);
$('speed').onchange = () => { if (timer !== null) play(); };
$('error').onclick = event => move(stepAt($('error'), event));
$('clear').onclick = () => { selection = null; draw(); };
plots.forEach((canvas, i) => {
  canvas.onclick = event => {
    selection = nearestPoint(canvas, event, points, maps && positions ? frame(runs[i], step) : null);
    pause();
    draw();
  };
  canvas.onkeydown = event => {
    if (event.key === 'Escape') selection = null;
    else if (event.key === 'ArrowRight') selection = ((selection ?? -1) + 1) % count;
    else if (event.key === 'ArrowLeft') selection = ((selection ?? 0) - 1 + count) % count;
    else return;
    event.preventDefault();
    pause();
    draw();
  };
});
$('python').onclick = () => { python = true; showCode(); };
$('javascript').onclick = () => { python = false; showCode(); };
$('copy-code').onclick = async () => {
  const feedback = $('copy-code').querySelector('span');
  try {
    await navigator.clipboard.writeText($('snippet-text').textContent);
    feedback.textContent = 'Copied';
  } catch {
    const range = document.createRange();
    range.selectNodeContents($('snippet-text'));
    getSelection().removeAllRanges();
    getSelection().addRange(range);
    feedback.textContent = 'Selected';
  }
  setTimeout(() => { feedback.textContent = 'Copy'; }, 1800);
};

function compare(id) {
  const partner = {
    kmeans: 'fcm', fcm: 'kmeans', efcm: 'fcm', rcm: 'kmeans',
    rscm: 'rmcm', rmcm: method('rscm') ? 'rscm' : 'rcm', rmcm2: 'rmcm',
    som: 'batchSom', batchSom: 'som', stvq: 'somOlp', somOlp: method('stvq') ? 'stvq' : 'batchSom',
  }[id];
  positions = false;
  family(Boolean(method(id).map), [partner, id]);
  if ($('parameters').hidden) $('settings').click();
  location.hash = 'playground';
}

function movePoint() {
  const input = $('probe-x');
  $('position').value = 'x = ' + input.valueAsNumber.toFixed(2);
  progress(input);
  const labels = ['k-means', 'FCM (m = 2)', 'RCM (α = 1.35)'];
  const rows = votes(input.valueAsNumber).map((v, i) => {
    const pct = Math.round(100 * v);
    const row = document.createElement('div');
    row.innerHTML = '<span>' + labels[i] + '</span><b>' + pct + '%</b>' +
      '<div class="bar"><span style="width:' + pct + '%"></span></div><b>' + (100 - pct) + '%</b>';
    return row;
  });
  $('votes').replaceChildren(...rows);
}
$('probe').hidden = false;
$('probe-x').oninput = movePoint;
movePoint();

methods.forEach(entry => $(entry.map ? 'map-list' : 'cluster-list').append(reading(entry, compare)));
const navigation = [...document.querySelectorAll('nav a')];
function activeSection() {
  const current = navigation.filter(link => document.querySelector(link.hash).getBoundingClientRect().top <= 90).at(-1);
  navigation.forEach(link => {
    if (link === current) link.setAttribute('aria-current', 'location');
    else link.removeAttribute('aria-current');
  });
}
window.addEventListener('scroll', activeSection, { passive: true });
window.addEventListener('resize', () => { masthead($('clouds')); draw(); });
document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); });
family(false);
masthead($('clouds'));
activeSection();
