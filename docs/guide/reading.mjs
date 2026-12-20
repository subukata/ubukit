import { method } from './experiment.mjs';

// Each entry pairs an intuitive rule with its mathematical form and a control to try.
const notes = {
  kmeans: [
    'Nearest center',
    'Each point joins the closest center. Every center then moves to the mean of its group. The straight boundaries in the plot are the places where two centers are equally far away.',
    'uᵢⱼ = 1 if j is the closest center, 0 otherwise',
    'Try two moons. A straight boundary can cut through a curved group even with two centers.',
  ],
  fcm: [
    'Distance ratios',
    'Fuzzy c-means (FCM) turns relative distances into shares that add up to one for each point. Here dᵢⱼ is the distance from point i to center j. An exact match takes all the weight, split equally if several centers coincide.',
    'uᵢⱼ ∝ dᵢⱼ<sup>−2/(m−1)</sup> &nbsp; · &nbsp; wᵢⱼ = uᵢⱼ<sup>m</sup>',
    'Select a point near a boundary. Raise the fuzzifier m to spread its membership across more clusters.',
  ],
  efcm: [
    'Temperature',
    'Entropy-regularized fuzzy c-means uses the squared distance itself. Its temperature τ is in squared data units. Each center uses the membership directly as its weight.',
    'uᵢⱼ ∝ exp(−dᵢⱼ² / τ) &nbsp; · &nbsp; wᵢⱼ = uᵢⱼ',
    'Lower the temperature to make the nearest center dominate. Large temperatures can pull all centers to the same location.',
  ],
  rcm: [
    'Admissible centers',
    'Rough c-means (RCM) shares a point equally among all centers close enough to compete with the nearest one. In this example the additive margin is zero. A point with one eligible center belongs to its lower approximation.',
    'Aᵢ = { j ∣ dᵢⱼ ≤ α minₖ dᵢₖ } &nbsp; · &nbsp; uᵢⱼ = 1 / |Aᵢ| for j ∈ Aᵢ',
    'Increase α above 1 and look for wider regions of shared membership at the edges of the clusters.',
  ],
  rscm: [
    'Distinct neighbor labels',
    'Rough set c-means (πRSCM) labels each point by its nearest center. A point belongs to the upper approximation of every cluster represented within radius δ. Each of these clusters gets an equal share.',
    'Aᵢ = { labels within δ of point i } &nbsp; · &nbsp; uᵢⱼ = 1 / |Aᵢ| for j ∈ Aᵢ',
    'With a three-to-one split the two clusters each get 50%. Compare with RMCM at the same radius. The lowest index wins a label tie.',
  ],
  rmcm: [
    'Neighbor counts',
    'Rough membership c-means labels each point by its nearest center, then counts the labels within radius δ, including the point itself. The fraction for each label is the weight in the center update.',
    'uᵢⱼ = number of neighbors labeled j / number of neighbors',
    'Three neighbors in one cluster and one in another give memberships of 75% and 25%. Change δ to vary the vote.',
  ],
  rmcm2: [
    'Votes that minimize the objective',
    'A vote at point j affects every point i whose neighborhood includes j. Each such point contributes its squared distance to each center divided by its neighborhood size. The center with the lowest total wins the vote. Each point then averages its neighbors’ votes.',
    'D<sub>ic</sub> = ‖xᵢ − v<sub>c</sub>‖² &nbsp; · &nbsp; H = one-hot row minima of PᵀD &nbsp; · &nbsp; U = PH',
    'Compare with RMCM at the same radius. Near dense and sparse regions, the winning vote can differ from the nearest center. P gives equal weight to each neighbor in a row.',
  ],
  som: [
    'One point at a time',
    'The closest center wins the current point. Each prototype moves a fraction of the way toward the point, scaled by the learning rate η and its grid proximity h to the winner b.',
    'wⱼ ← wⱼ + η h(b, j) (x − wⱼ)',
    'Replay the first few epochs with a wide initial neighborhood to see distant units move together.',
  ],
  batchSom: [
    'One pass at a time',
    'Assign all points to their nearest prototypes before moving any of them. Each prototype then takes a weighted mean of the data. A point receives more weight when its winning unit is close to this unit on the grid.',
    'wⱼ ← ∑ᵢ h(bᵢ, j) xᵢ / ∑ᵢ h(bᵢ, j)',
    'Watch the grid stretch across the data as the width decreases toward half a grid step.',
  ],
  stvq: [
    'Neighborhood costs',
    'Soft topographic vector quantization spreads a point’s probability across units. The cost of unit j averages squared distances to prototypes in its Gaussian neighborhood. Each row of H sums to one. The update uses P H as its weights.',
    'Cᵢⱼ = ∑ₖ Hⱼₖ dᵢₖ² &nbsp; · &nbsp; Pᵢⱼ ∝ exp(−Cᵢⱼ / λ)',
    'The most probable unit gives the default position. Select continuous coordinates to use P R, the weighted mean of grid locations. Only the reported embedding changes.',
  ],
  somOlp: [
    'Continuous positions',
    'SOM with optimized latent positions starts with probabilities based on distance in the data. From the next step, a second cost penalizes units far from the point’s previous position vᵢ on the grid. Each new position is a probability-weighted mean of unit coordinates rⱼ.',
    'Cᵢⱼ = dᵢⱼ² + γ ‖vᵢ − rⱼ‖² &nbsp; · &nbsp; vᵢ ← ∑ⱼ Pᵢⱼ rⱼ',
    'The probabilities are proportional to exp(−Cᵢⱼ / λ). Set γ to zero to remove the cost of moving across the grid.',
  ],
};

export function reading(entry, compare) {
  const [hint, description, equation, tip] = notes[entry.id];
  const block = document.createElement('details');
  block.innerHTML = '<summary><strong>' + entry.name + '</strong><span>' + hint + '</span></summary>' +
    '<p>' + description + '</p><div class="formula">' + equation + '</div><p>' + tip + '</p>' +
    '<button>Try ' + entry.name + '</button>';
  block.querySelector('button').onclick = () => compare(entry.id);
  return block;
}

const snake = key => key.replace(/[A-Z]/g, letter => '_' + letter.toLowerCase());

export function example(runs, size, python) {
  const lines = python ? [
    'import json', 'from pathlib import Path', 'import ubukit as ub', '',
    'data = json.loads(Path("points.json").read_text())',
  ] : [
    'import { readFileSync } from "node:fs";', 'import * as ub from "ubukit";', '',
    'const data = JSON.parse(readFileSync("points.json", "utf8"));',
  ];
  for (const [index, { id, options }] of runs.entries()) {
    const name = index ? 'second' : 'first';
    const shape = method(id).map ? '[' + size + ', ' + size + ']' : size;
    const args = [];
    for (const [key, value] of Object.entries(options)) {
      if (key === 'init' && value === 'pca') continue;
      let literal = key === 'init' ? 'data["init"]' : JSON.stringify(value);
      if (python && typeof value === 'boolean') literal = value ? 'True' : 'False';
      args.push((python ? snake(key) + '=' : key + ': ') + literal);
    }
    const call = 'ub.' + (python ? snake(id) : id) + '(data["X"], ' + shape + ', ';
    lines.push(python ? name + ' = ' + call + args.join(', ') + ')'
      : 'const ' + name + ' = ' + call + '{ ' + args.join(', ') + ' });');
  }
  lines.push('', python ? 'print(first.centers, second.centers)' : 'console.log(ub.toRows(first.centers), ub.toRows(second.centers));');
  return lines.join('\n');
}
