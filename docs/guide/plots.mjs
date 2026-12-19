import { extent, field, frame, limit, method, shares } from './experiment.mjs';

const palette = ['#00a886', '#2468ed', '#8c51de', '#f06041', '#f09908', '#009cca', '#e0488b', '#619f25'];
const rgb = palette.map(hex => hex.slice(1).match(/../g).map(p => parseInt(p, 16)));
const traces = ['#2254da', '#ec6041'];
const [xMax, yMax] = extent;

function prepare(canvas) {
  const { width, height } = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  return { ctx, width, height };
}

function dot(ctx, x, y, radius, color, edge, lineWidth = 1) {
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, 2 * Math.PI);
  ctx.fillStyle = color;
  ctx.fill();
  if (edge) {
    ctx.lineWidth = lineWidth;
    ctx.strokeStyle = edge;
    ctx.stroke();
  }
}

// Two small point clouds at the margins of the title, in page coordinates.
export function masthead(canvas) {
  const { ctx, width, height } = prepare(canvas);
  if (!width) return;
  const room = Math.min((width - 680) / 2, width * 0.21);
  if (room < 70) return;
  let s = 32;
  const rand = () => ((s = (s * 16807) % 2147483647) / 2147483647);
  const cloud = (x, y, angle, color) => {
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(angle);
    const rx = Math.min(72, room * 0.29), ry = rx * 0.48;
    for (const r of [0.68, 1.17, 1.65, 2.18]) {
      ctx.beginPath();
      ctx.ellipse(0, 0, rx * r, ry * r, 0, 0, 2 * Math.PI);
      ctx.strokeStyle = color;
      ctx.lineWidth = 0.8;
      ctx.globalAlpha = 0.15;
      ctx.stroke();
    }
    for (let i = 0; i < 310; i++) {
      const a = 2 * Math.PI * rand(), r = Math.sqrt(-2 * Math.log(rand()));
      ctx.globalAlpha = 0.14 + rand() * 0.56;
      dot(ctx, Math.cos(a) * r * rx, Math.sin(a) * r * ry, 0.55 + rand() * 1.34, color);
    }
    ctx.restore();
  };
  cloud(room * 0.29, height * 0.62, -0.38, '#336df6');
  cloud(room * 0.68, height * 0.38, 0.47, '#05af9f');
  cloud(width - room * 0.69, height * 0.56, -0.46, '#7753de');
  cloud(width - room * 0.24, height * 0.4, 0.39, '#f5793c');
}

function mixed(row) {
  let r = 0, g = 0, b = 0;
  for (let i = 0; i < row.length; i++) {
    r += rgb[i][0] * row[i];
    g += rgb[i][1] * row[i];
    b += rgb[i][2] * row[i];
  }
  return [r, g, b];
}

// Clip the visible rectangle against the perpendicular bisectors for one cell.
function cell(cx, cy, centers) {
  let polygon = [[-xMax, -yMax], [xMax, -yMax], [xMax, yMax], [-xMax, yMax]];
  for (const [x, y] of centers) {
    const side = ([u, v]) => (u - (x + cx) / 2) * (x - cx) + (v - (y + cy) / 2) * (y - cy);
    const clipped = [];
    for (let i = 0; i < polygon.length; i++) {
      const p = polygon[i], q = polygon[(i + 1) % polygon.length];
      const a = side(p), b = side(q);
      if (a <= 0) clipped.push(p);
      if ((a < 0 && b > 0) || (a > 0 && b < 0)) {
        const t = a / (a - b);
        clipped.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]);
      }
    }
    polygon = clipped;
  }
  return polygon;
}

const cols = 144, rows = 120;
const probes = Array.from({ length: cols * rows }, (_, i) => [
  ((i % cols + 0.5) * 2 / cols - 1) * xMax, (1 - (Math.floor(i / cols) + 0.5) * 2 / rows) * yMax,
]);

// Render a small, interpolated image of the assignment rule at the current step.
function background(run, current) {
  const result = field(run, current, probes);
  if (!result) return null;
  const layer = document.createElement('canvas');
  layer.width = cols;
  layer.height = rows;
  const ctx = layer.getContext('2d'), image = ctx.createImageData(cols, rows);
  for (let i = 0; i < probes.length; i++) {
    const row = shares(result, i);
    image.data.set(mixed(row), i * 4);
    image.data[i * 4 + 3] = 45 * Math.max(...row);
  }
  ctx.putImageData(image, 0, 0);
  return layer;
}

export function color(index, size, map) {
  if (!map) return palette[index];
  const row = Math.floor(index / size), col = index % size;
  return 'hsl(' + (210 + 112 * col / (size - 1) - 60 * row / (size - 1)) + ' 72% 49%)';
}

function embedded(result, i) {
  const scale = 6 / (Math.sqrt(result.centers.rows) - 1);
  return [result.embedding.data[2 * i + 1] * scale - 3, 3 - result.embedding.data[2 * i] * scale];
}

function drawEmbedding(ctx, points, result, selected, cx, cy, size, radius) {
  const scale = 6 / (size - 1);
  ctx.strokeStyle = '#dde4ef';
  ctx.beginPath();
  for (let j = 0; j < size; j++) {
    const v = j * scale - 3;
    ctx.moveTo(cx(-3), cy(v)); ctx.lineTo(cx(3), cy(v));
    ctx.moveTo(cx(v), cy(-3)); ctx.lineTo(cx(v), cy(3));
  }
  ctx.stroke();
  // Discrete assignments stack. The area of a disk shows the number of points.
  const positions = new Map();
  points.forEach((_, i) => {
    const [x, y] = embedded(result, i);
    const id = x + ',' + y;
    if (!positions.has(id)) positions.set(id, { x, y, i, n: 0 });
    positions.get(id).n++;
  });
  ctx.globalAlpha = 0.78;
  for (const { x, y, i, n } of positions.values()) {
    const r = Math.min(0.45 * (cx(scale) - cx(0)), radius * Math.sqrt(n));
    dot(ctx, cx(x), cy(y), r, color(result.labels[i], size, true));
  }
  ctx.globalAlpha = 1;
  if (selected !== null) {
    const [x, y] = embedded(result, selected);
    dot(ctx, cx(x), cy(y), radius + 4, 'white', '#11213a', 2);
  }
}

export function scatter(canvas, points, run, step, selected, embedding) {
  const { ctx, width, height } = prepare(canvas);
  const current = frame(run, step), { map } = method(run.id);
  const { centers, labels, membership } = current;
  const cx = v => (v / xMax + 1) * width / 2, cy = v => (1 - v / yMax) * height / 2;
  const size = Math.sqrt(centers.rows);
  ctx.fillStyle = '#fbfcff';
  ctx.fillRect(0, 0, width, height);
  if (embedding) {
    drawEmbedding(ctx, points, current, selected, cx, cy, size, Math.max(1, width / 170));
    return;
  }
  if (run.id === 'kmeans') {
    const before = Array.isArray(current.before) ? current.before.flat() : current.before.data;
    const sites = Array.from({ length: centers.rows }, (_, j) => [before[j * 2], before[j * 2 + 1]]);
    sites.forEach(([x, y], i) => {
      ctx.beginPath();
      for (const [a, b] of cell(x, y, sites)) ctx.lineTo(cx(a), cy(b));
      ctx.closePath();
      ctx.fillStyle = palette[i] + '15';
      ctx.fill();
      ctx.strokeStyle = '#7184a358';
      ctx.lineWidth = 0.8;
      ctx.stroke();
    });
  } else if (!map) {
    if (!('layer' in current)) current.layer = background(run, current);
    if (current.layer) ctx.drawImage(current.layer, 0, 0, width, height);
  }
  const radius = Math.max(1.1, width / 147);
  ctx.globalAlpha = map ? 0.54 : 0.82;
  points.forEach(([x, y], i) => {
    const tone = membership && !map ? 'rgb(' + mixed(shares(current, i)).join(',') + ')' : color(labels[i], size, map);
    dot(ctx, cx(x), cy(y), radius, tone);
  });
  ctx.globalAlpha = 1;
  const pos = i => [cx(centers.data[i * 2]), cy(centers.data[i * 2 + 1])];
  if (map) {
    ctx.beginPath();
    for (let i = 0; i < centers.rows; i++) {
      if (i % size) { ctx.moveTo(...pos(i - 1)); ctx.lineTo(...pos(i)); }
      if (i >= size) { ctx.moveTo(...pos(i - size)); ctx.lineTo(...pos(i)); }
    }
    ctx.strokeStyle = '#122d55';
    ctx.lineWidth = 1.4;
    ctx.stroke();
    for (let i = 0; i < centers.rows; i++) dot(ctx, ...pos(i), radius * 1.45, 'white', '#152a48', 1.7);
  } else {
    const arm = Math.max(4, width * 0.019);
    for (let i = 0; i < centers.rows; i++) {
      const [x, y] = pos(i);
      ctx.beginPath();
      ctx.moveTo(x - arm, y - arm); ctx.lineTo(x + arm, y + arm);
      ctx.moveTo(x - arm, y + arm); ctx.lineTo(x + arm, y - arm);
      ctx.lineCap = 'round';
      ctx.strokeStyle = 'white'; ctx.lineWidth = 6; ctx.stroke();
      ctx.strokeStyle = '#0c1a34'; ctx.lineWidth = 3; ctx.stroke();
    }
  }
  if (selected !== null) {
    const [x, y] = points[selected];
    dot(ctx, cx(x), cy(y), radius + 5, '#ffffff70', '#fff', 4);
    dot(ctx, cx(x), cy(y), radius + 5, 'transparent', '#111e39', 2);
  }
}

export function nearestPoint(canvas, event, points, result) {
  const box = canvas.getBoundingClientRect();
  const x = ((event.clientX - box.left) / box.width * 2 - 1) * xMax;
  const y = (1 - (event.clientY - box.top) / box.height * 2) * yMax;
  let best = Infinity, index;
  points.forEach((p, i) => {
    const [a, b] = result ? embedded(result, i) : p;
    const d = (x - a) ** 2 + (y - b) ** 2;
    if (d < best) { best = d; index = i; }
  });
  return index;
}

const pad = { left: 42, right: 10, top: 12, bottom: 43 };

export function stepAt(canvas, event) {
  const box = canvas.getBoundingClientRect();
  const fraction = (event.clientX - box.left - pad.left) / (box.width - pad.left - pad.right);
  return Math.max(1, Math.min(limit, Math.round(1 + fraction * (limit - 1))));
}

export function errorPlot(canvas, runs, step) {
  const { ctx, width, height } = prepare(canvas);
  const { left, top } = pad, right = width - pad.right, bottom = height - pad.bottom;
  const values = runs.flatMap(r => r.frames.map(f => f.mse));
  const min = Math.min(...values), max = Math.max(...values);
  const ticks = height < 190 ? 3 : 5;
  const span = Math.max(max - min, 0.01);
  const unit = 10 ** Math.floor(Math.log10(span / ticks));
  const spacing = Math.ceil(span / ticks / unit) * unit;
  const low = Math.floor(min / spacing) * spacing, high = Math.ceil(max / spacing) * spacing;
  const x = t => left + (t - 1) / (limit - 1) * (right - left);
  const y = value => bottom - (value - low) / (high - low) * (bottom - top);
  ctx.font = '13px "Segoe UI", sans-serif';
  ctx.fillStyle = '#62728a';
  ctx.textAlign = 'right';
  for (let value = low; value <= high + spacing * 0.1; value += spacing) {
    ctx.fillText(value.toFixed(Math.max(1, -Math.round(Math.log10(unit)))), left - 7, y(value) + 4);
    ctx.strokeStyle = '#dfe5ed';
    ctx.beginPath(); ctx.moveTo(left, y(value)); ctx.lineTo(right, y(value)); ctx.stroke();
  }
  ctx.textAlign = 'center';
  for (const t of [1, 5, 10, 15, limit]) {
    ctx.fillText(t, x(t), bottom + 17);
    ctx.strokeStyle = '#edf1f6';
    ctx.beginPath(); ctx.moveTo(x(t), bottom); ctx.lineTo(x(t), top); ctx.stroke();
  }
  ctx.fillText('Iteration', (left + right) / 2, height - 4);
  ctx.strokeStyle = '#6b7c93';
  ctx.setLineDash([3, 4]);
  ctx.beginPath(); ctx.moveTo(x(step), top); ctx.lineTo(x(step), bottom); ctx.stroke();
  runs.forEach((run, i) => {
    ctx.strokeStyle = traces[i];
    ctx.lineWidth = 2.5;
    ctx.lineJoin = 'round';
    ctx.setLineDash(i === 0 ? [] : [7, 4]);
    for (const [from, to, opacity] of [[step, limit, 0.4], [1, step, 1]]) {
      ctx.globalAlpha = opacity;
      ctx.beginPath();
      for (let t = from; t <= to; t++) ctx.lineTo(x(t), y(frame(run, t).mse));
      ctx.stroke();
    }
    ctx.setLineDash([]);
    dot(ctx, x(step), y(frame(run, step).mse), i ? 4.1 : 5.5, traces[i], 'white', 1.7);
  });
}
