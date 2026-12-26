// The guide uses exactly the methods in the checkout it is served from.
import * as ub from '../../js/src/index.js';

export const limit = 20;
export const count = 1000;
export const methods = [
  { id: 'kmeans', name: 'k-means', params: {} },
  { id: 'fcm', name: 'Fuzzy c-means', params: { m: 2 } },
  { id: 'efcm', name: 'Entropy FCM', params: { tau: 0.9 } },
  { id: 'rcm', name: 'Rough c-means (RCM)', params: { alpha: 1.35 } },
  { id: 'rscm', name: 'RSCM', params: { delta: 0.7 } },
  { id: 'rmcm', name: 'RMCM', params: { delta: 0.7 } },
  { id: 'rmcm2', name: 'RMCM2', params: { delta: 0.7 } },
  { id: 'som', name: 'Online SOM', map: true, params: { sigma: 1.8, seed: 7 } },
  { id: 'batchSom', name: 'Batch SOM', map: true, params: { sigma: 1.8 } },
  { id: 'stvq', name: 'STVQ', map: true, params: { sigma: 0.65, lam: 0.45, continuous: false } },
  { id: 'somOlp', name: 'SOM-OLP', map: true, params: { lam: 0.45, gamma: 0.4 } },
].filter(method => typeof ub.steps[method.id] === 'function');

export function method(id) {
  return methods.find(entry => entry.id === id);
}

// Keep all coordinates in the same window, even when resampling.
export const extent = [4.5, 3.75];

export function sample(dataset, seed) {
  let s = seed;
  const uniform = () => ((s = (1664525 * s + 1013904223) >>> 0) / 2 ** 32);
  const normal = () => Math.sqrt(-2 * Math.log(1 - uniform())) * Math.cos(2 * Math.PI * uniform());
  const clouds = [[-2.2, 1.2], [0.3, 1.93], [2.31, 0.1], [0.65, -1.84], [-1.76, -1.32]];
  const points = [];
  while (points.length < count) {
    const i = points.length, t = uniform() * Math.PI, a = normal(), b = normal();
    let x, y;
    if (dataset === 'moons') {
      const side = i % 2 ? 1 : -1;
      x = side * (2.25 * Math.cos(t) - 1.12) + 0.22 * a;
      y = side * (2.25 * Math.sin(t) - 0.58) + 0.22 * b;
    } else if (dataset === 'rings') {
      const radius = (i % 3 ? 2.77 : 1.17) + 0.19 * a;
      x = radius * Math.cos(2 * t);
      y = radius * Math.sin(2 * t);
    } else if (dataset === 'streaks') {
      x = 2.25 * (i % 3 - 1) + 0.8 * a;
      y = 1.13 * a + 0.47 * b;
    } else {
      const [cx, cy] = clouds[i % clouds.length];
      x = cx + 0.78 * a;
      y = cy + 0.64 * b + (i % 2 ? 0.18 : -0.18) * a;
    }
    if (Math.abs(x) < extent[0] - 0.13 && Math.abs(y) < extent[1] - 0.13) points.push([x, y]);
  }
  return points;
}

// Intentionally start away from the solution to make the first updates visible.
export function start(k) {
  return Array.from({ length: k }, (_, i) => {
    const a = 2 * Math.PI * i / k + 1.87;
    return [1.33 * Math.cos(a) - 1.2, 1.33 * Math.sin(a) + 0.95];
  });
}

export function fit(points, size, id, params) {
  const { map } = method(id);
  const fixedSchedule = id === 'som' || id === 'batchSom';
  const init = map ? 'pca' : start(size);
  const options = { init, ...params, ...(fixedSchedule ? { epochs: limit } : { maxIter: limit }) };
  // STVQ's continuous positions require the full membership matrix. The
  // discrete positions are just a lookup, so we can show either after one fit.
  const training = id === 'stvq' ? { ...options, continuous: true } : options;
  const run = ub.steps[id](points, map ? [size, size] : size, training);
  const frames = [];
  for (const step of run) {
    const result = step.result();
    // Re-evaluate a common measure after each update. The training objectives differ.
    const mse = ub.apply.kmeans(points, result.centers).history[0] / points.length;
    frames.push({ ...result, mse, before: frames.at(-1)?.centers ?? init });
  }
  const result = { id, params, frames, options };
  if (id === 'stvq') {
    const continuous = frames.map(r => r.embedding);
    const discrete = frames.map(({ labels, unitCoordinates: units }) => {
      const data = new Float64Array(labels.length * 2);
      for (let i = 0; i < labels.length; i++) {
        data[2 * i] = units.data[2 * labels[i]];
        data[2 * i + 1] = units.data[2 * labels[i] + 1];
      }
      return { data, rows: labels.length, cols: 2 };
    });
    result.setContinuous = enabled => {
      options.continuous = enabled;
      const positions = enabled ? continuous : discrete;
      frames.forEach((r, i) => { r.embedding = positions[i]; });
    };
    result.setContinuous(params.continuous);
  }
  return result;
}

export function frame(run, step) {
  return run.frames[Math.min(step, run.frames.length) - 1];
}

export function votes(x) {
  const centers = [[0], [3]];
  return [
    ub.apply.kmeans([[x]], centers),
    ub.apply.fcm([[x]], centers, { m: 2 }),
    ub.apply.rcm([[x]], centers, { alpha: 1.35, beta: 0, p: 1 }),
  ].map(result => shares(result, 0)[0]);
}

export function shares(result, i) {
  const P = result.membership;
  if (P) return P.data.subarray(i * P.cols, (i + 1) * P.cols);
  const row = new Float64Array(result.centers.rows);
  row[result.labels[i]] = 1;
  return row;
}

// Only methods whose assignment depends on a point and the centers alone
// have a background field. Adding probe points would alter the rough graph.
export function field(run, result, probes) {
  if (run.id === 'fcm' || run.id === 'efcm') return ub.apply[run.id](probes, result.before, run.params);
  if (run.id === 'rcm') return ub.apply.rcm(probes, result.before, { ...run.params, beta: 0, p: 1 });
  return null;
}
