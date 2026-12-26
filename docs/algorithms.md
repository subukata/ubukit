# Algorithms

This file follows the main branch: what is marked *Unreleased* is not in the
released packages yet, and the equations of a release are at its tag
(`https://github.com/subukata/ubukit/tree/v<version>/docs`).

Every method repeats one step on data $X = \{x_i\}_{i=1}^N \subset \mathbb{R}^D$
and prototypes $V = \{v_c\}_{c=1}^K$ under the same stopping rule. All
clustering methods and three of the maps use the standard alternating step
(the online SOM's step is one epoch; `kmeans` computes the same step with
Hamerly's bounds, which skip only distances that cannot change a label):

$$
d_{ic}^2 = \lVert x_i - v_c \rVert^2
\;\longrightarrow\;
U = \mathrm{assign}(D)
\;\longrightarrow\;
v_c = \frac{\sum_i w(U)_{ic}\, x_i}{\sum_i w(U)_{ic}}
$$

Inputs must be numbers (not booleans, strings or missing values), finite,
with row norms below $10^{150}$ and, unless all rows are
equal, some feature spanning at least $10^{-150}$, so that squared distances
neither overflow nor all vanish; other inputs raise an error, so standardize
data first. A prototype with no mass keeps its previous position. The loop
stops when no prototype coordinate moves more than `tol` times the RMS radius
of the centered data (`tol = 0`: the prototypes did not move at all, which
for `som_olp` leaves the memberships free to change once more), or after
`max_iter` iterations; the maps `som` and `batch_som` run a fixed schedule of
`epochs` instead. `stop_reason` names the rule that holds at a result's
iteration, `"tol"`, `"limit"` (the iteration limit, without the tolerance)
or `"schedule"`, and `None` in a per-iteration result where none holds yet.
Stopping says nothing about the quality of the partition (see "Degenerate
solutions").

A Result is the state of its last iteration. For the clustering methods,
`stvq` and `som_olp`, `labels` and `membership` (and the maps' `embedding`) come from
the assignment with the previous prototypes, and `centers` from the update
that follows: they are the weighted means of the returned memberships,
except for a prototype without mass. `history` holds the objective at each
assignment. Outside a fixed point, assigning the data to the returned
centers, as `apply` does, can therefore change the memberships, most after
an early stop; for `som_olp`, whose assignment also depends on the previous
memberships, even at the end of a run (see "Applying trained prototypes").
`som` and `batch_som` return the best-matching units of their final
prototypes, which are weighted by the neighborhood and so in general not the
means of their units' points.

The data are an input of every iteration, so a run can go on with new data,
for example points that move. The prototypes keep their positions, and the
method keeps what belongs to its model: the schedule and random state of
the maps, and the memberships of `som_olp`, which give each point its latent
position. Points are known only by their rows, so `som_olp` keeps the
memberships while the number of rows stays the same, taking row $i$ to be
the same point as before; when it changes, the next iteration starts
without them, as the first does. Rows that are other points, such as
batches of equal size, must therefore not be sent to `som_olp`, whose next
iteration would give them the latent positions of the old points. What
belongs to the old data only, such as Hamerly's bounds or the neighborhood
graph of `rscm`, `rmcm` and `rmcm2`, is built again. The run ends when the
tolerance holds and no new data arrive, or after `max_iter` iterations
(`None` in Python and `Infinity` in JavaScript for no limit). For maps that
follow moving data, a constant neighborhood width (`sigma = sigma_end`)
keeps the schedule from narrowing over time.

The default initialization, shared by the clustering methods, is greedy
k-means++ seeding (each seed is the best, by the resulting sum of squared
distances, of $2 + \lfloor \ln K \rfloor$ points drawn in proportion to the
squared distance to the nearest seed) followed by one k-means step: each seed
moves to the mean of the points nearest to it. Seeds are data points, and a
prototype exactly on a data point gives that point membership 1; with the
column-scaled weights of `fcm` the point then holds almost all of the
prototype's weight for large $m$, and the prototype stalls there (with
$m = 50$ in the benchmark data the prototypes moved less than `tol` and the
run stopped after one iteration). After the step a prototype sits on a data
point only when its cell holds that point alone. A cell is empty only when
seeds coincide, which needs fewer distinct points than $K$; such seeds stay
where they are, and coincident prototypes stay together.

| Method | `assign(D)` | weight $w(U)_{ic}$ |
|---|---|---|
| `kmeans` | $u_{ic} = 1$ for $c = \arg\min_j d_{ij}$ (lowest index on ties) | $u$ |
| `fcm` | $u_{ic} \propto d_{ic}^{-2/(m-1)}$ | $u^m$ |
| `efcm` | $u_{ic} \propto \exp(-d_{ic}^2/\tau)$ | $u$ |
| `rcm` | $u_{ic} = \mathbf{1}[c \in A_i] / \lvert A_i \rvert$ | $u$ |
| `rscm` | $u_{ic} \propto \mathbf{1}[(P H)_{ic} > 0]$ within each row | $u$ |
| `rmcm` | $U = P H$ from nearest-center votes | $u$ |
| `rmcm2` | $U = P H$ from votes minimizing $P^\top D$ row by row | $u$ |
| `batch_som` | $u_{ij} = h_t(\mathrm{bmu}_i, j)$ | $u$ |
| `stvq` | $p_{ij} \propto \exp(-\sum_k h_{jk} d_{ik}^2/\lambda)$ | $(P H)_{ij}$ |
| `som_olp` | $p_{ij} \propto \exp\!\big(-(d_{ij}^2 + \gamma \lVert v_i - r_j \rVert^2)/\lambda\big)$ | $p$ |

## Fuzzy c-means (`fcm`)

Minimizes $J_m = \sum_{i,c} u_{ic}^m d_{ic}^2$ subject to $\sum_c u_{ic} = 1$
(Bezdek, 1981). The membership update is evaluated as
$u_{ic} \propto (d_{i,\min}^2 / d_{ic}^2)^{1/(m-1)}$, the softmax of
$-\log d_{ic}^2 / (m-1)$ without logarithms: the ratios lie in $(0, 1]$, so it
is stable for every $m > 1$ and tends to k-means as $m \to 1$. It is the only
membership rule that divides by a distance: squared distances are clipped
at the smallest positive normal number, so a point on a prototype gets
membership 1 there, shared equally among prototypes exactly on it, which is
the limit of the formula (Bezdek's rule for $d_{ic} = 0$). Each
column of $u^m$ is evaluated as $(u_{ic} / \max_j u_{jc})^m$, which leaves the
weighted means unchanged and cannot underflow to all zeros for large $m$.
`history` holds $J_m$ per iteration, computed with the memberships as
$\sum_i d_{i,\min}^2\, s_i^{1-m}$, where
$s_i = \sum_c (d_{i,\min}^2 / d_{ic}^2)^{1/(m-1)}$ is the sum that normalizes
them; this equals $J_m$ at the memberships of the same distances, since
$u_{i,\max} = 1/s_i$.

## Entropy-regularized FCM (`efcm`)

Minimizes $\sum u_{ic} d_{ic}^2 + \tau \sum u_{ic} \log u_{ic}$ (Miyamoto &
Mukaidono, 1997), giving a softmax of $-d^2/\tau$ with linear center weights.
The softmax is evaluated as $\exp(-(d_{ic}^2 - d_{i,\min}^2)/\tau)$,
normalized: every exponent lies in $[-\infty, 0]$, so a $\tau$ however small
against the distances gives the hard memberships of its limit, k-means,
rather than an overflow. `history` holds the objective, computed with the
memberships as the sum of the soft minima
$d_{i,\min}^2 - \tau \log \sum_c \exp(-(d_{ic}^2 - d_{i,\min}^2)/\tau)$,
from the row minima and sums that the softmax computes; this equals the
objective at the memberships of the same distances (and likewise for
`stvq` and `som_olp` with their costs and $\lambda$). A $\tau$ (or $\lambda$) so large
that this sum, about $-N \tau \log K$, overflows float64 raises an error.

## Degenerate solutions (`fcm`, `efcm`)

With every prototype at the mean $\bar x$ of the data, all distances from a
point are equal, the memberships are $1/K$ and the update returns $\bar x$:
the mean is a fixed point for every $m$ and $\tau$. Linearizing the update
around it (Yu, Cheng & Huang, 2004) shows that differences $\delta$ between
prototypes evolve as $\delta' = \frac{2m}{m-1} M \delta$ for `fcm`, with
$M = \frac1N \sum_i y_i y_i^\top / \lVert y_i \rVert^2$ and
$y_i = x_i - \bar x$, and as $\delta' = \frac{2}{\tau} S \delta$ for `efcm`,
with $S$ the covariance of the data. The collapsed state therefore attracts
the iteration when

$$
m \ge m^* = \frac{1}{1 - 2\lambda_{\max}(M)} \;\;(\lambda_{\max}(M) < \tfrac12),
\qquad \tau \ge \tau^* = 2\lambda_{\max}(S),
$$

the second being the critical temperature of deterministic annealing (Rose,
1998), which also applies to $\lambda$ in `som_olp` with $\gamma = 0$ (the
latent term changes it: with $X = \{-1, 1\}$, two units, $\gamma = 10$ and
the prototypes started on the points, $\lambda = 3 > \tau^* = 2$ leaves them
apart). The eigenvalues of $M$
sum to 1, so in two dimensions $\lambda_{\max}(M) \ge \frac12$ and `fcm`
never collapses, while for $D$ roughly isotropic features $m^* \approx
D/(D-2)$: already 1.14 for $D = 16$, so the default $m = 2$ can collapse from
about five dimensions on (Winkler, Klawonn & Kruse, 2011). Above $m^*$ the
collapse is possible, not certain: the iteration converges to a local
minimum or saddle point of the objective, and which one depends on the start.

A lower objective is not a better partition. Past $m^*$ the collapsed state
has the lowest $J_m$ yet labels no better than chance (ARI 0.03 to 0.19 in
the benchmark data), and `stop_reason == "tol"` only says that the
prototypes stopped moving. Keep $m$ below $m^*$ (often 1.2 to 1.5 in high dimensions) and
$\tau$ below $\tau^*$, and check that the prototypes have not merged, for
example by their spread around the mean, or compare with known labels.

## Rough c-means (`rcm`)

Cluster $c$ is admissible for $x_i$ when

$$
d_{ic}^{\,p} \le (\alpha\, d_{i,\min})^p + \beta^p ,
$$

and $x_i$ shares unit membership equally among its admissible set $A_i$:
membership 1 puts it in the lower approximation of its cluster, and a share
of $1/\lvert A_i \rvert < 1$ in the boundary of those clusters.
$p = 1$ is RCM; other $p$ give ExRCM. $\alpha \ge 1$ and $\beta \ge 0$ widen the
upper approximation; $\alpha = 1, \beta = 0$ is k-means. The radius is computed
in scaled form to avoid overflow and underflow of the powers.

## Rough set c-means (`rscm`)

*Unreleased; planned for 0.5.0.*

This is πRSCM ([Ubukata et al., 2018, Algorithm 5](https://doi.org/10.20965/jaciii.2018.p0956)).
Each point votes for its nearest center. Let $H$ be the one-hot matrix
of these votes and $P$ the row-normalized neighborhood matrix,

$$
N_i = \{j : \lVert x_i - x_j \rVert \le \delta\}, \qquad
P_{ij} = \mathbf{1}[j \in N_i] / |N_i|.
$$

Every point counts itself. `max_edges` bounds the total number of directed
edges, including self loops. Python counts the edges before building the
graph and JavaScript stops when the count exceeds the bound.

A point belongs to the upper approximation of each cluster represented
in its neighborhood. Its weight is shared equally among these clusters,

$$
A_{ic} = \mathbf{1}[(P H)_{ic} > 0], \qquad
u_{ic} = \frac{A_{ic}}{\sum_j A_{ij}}.
$$

For example, fractions $(3/4, 1/4, 0)$ give memberships $(1/2, 1/2, 0)$.

## Rough membership c-means (`rmcm`)

[RMCM](https://doi.org/10.20965/jaciii.2018.p0956) uses the same $P$ and
nearest-center votes $H$. Its memberships $U = P H$ are the fractions
themselves, so the example above gives $(3/4, 1/4, 0)$.

## Objective function-based rough membership c-means (`rmcm2`)

*Unreleased; planned for 0.5.0.*

[RMCM2](https://doi.org/10.1016/j.ins.2020.10.037) chooses the one-hot
votes $H$ to minimize the objective for fixed centers. With
$D_{ic} = \lVert x_i - v_c \rVert^2$ and $U = P H$,

$$
J(H,V) = \sum_{i,c} U_{ic} D_{ic}
       = \sum_{j,c} H_{jc} \underbrace{\sum_i P_{ij}D_{ic}}_{(P^\top D)_{jc}}.
$$

Point $j$ votes for the smallest entry in row $j$ of $P^\top D$, breaking
ties by lowest cluster index. The sum of these minima gives `history` at
that assignment. Each point $i$ averages the votes **it counts** using
row $i$ of $P$, so the two products use opposite directions. Even with a
symmetric radius relation, $P_{ij}$ and $P_{ji}$ differ when neighborhood
sizes differ. For a directed relation the reverse edge can be absent.
The public methods construct radius neighborhoods.

For all three neighborhood methods, `membership` holds $U$ and `labels`
selects the largest entry of each row, breaking ties by lowest index.
These labels can differ from the intermediate votes. The centers are

$$
v_c = \frac{\sum_i u_{ic} x_i}{\sum_i u_{ic}}.
$$

An empty cluster keeps its previous center. The run stops when centers
no longer move or at `max_iter`. For RMCM2 each assignment and each center
update minimizes $J$ in its own variables.

## Self-organizing maps

Units $j$ sit at grid coordinates $r_j$ (unit $j$ = `row * cols + col` at
`(row, col)`), or at the coordinates given as a (K, Q) array (`som`,
`stvq`, `som_olp`). A map's Result holds them at their original scale in
`unit_coordinates`, and `centers[j]` is the prototype of unit $j$. `som` and
`batch_som` embed each point at its best-matching unit's coordinates. Unless
`init` is given, prototypes start along the leading principal axes, one for
each column of the coordinates up to $D$: on a rectangular grid the plane of
the two leading axes, grid rows along the first. Each column is centered and
spread over $\pm$`pca_scale` standard deviations of its axis (2 for `som`
and `batch_som`); a start too large or too small for the scale contract
that given prototypes must keep raises an error. Each axis
is oriented so that its first clearly nonzero component is positive, which
stays well defined when components tie in magnitude, as for standardized
2-D data. Python takes the axes from the smaller of $X^\top X$ and $X X^\top$;
JavaScript uses Rayleigh–Ritz on a Krylov basis of at most 64 vectors, which
is exact for $D \le 64$ and never forms the $D \times D$ covariance.
For `som` and `batch_som` the neighborhood is $h_t(b, j) = \exp(-\lVert r_b - r_j \rVert^2 / 2\sigma_t^2)$
with $\sigma_t$ decaying geometrically from `sigma` (half the grid extent) to
`sigma_end`. It is evaluated as $\exp(-\lVert (r_b - r_j)/\sigma_t \rVert^2 / 2)$,
the grid differences divided by $\sigma_t$ before squaring, never by
$\sigma_t^2$, which underflows for a tiny width: such a width gives its
limit, the winner alone. Each geometric schedule from $a$ to $b$ is
evaluated as $a^{1-f} b^f$, never through the ratio $b/a$, which over- or
underflows when the ends are far apart.

- `som`: per sample, $w_j \leftarrow w_j + \eta_t h_t(\mathrm{bmu}, j)(x - w_j)$
  with $\eta_t$ decaying geometrically from `lr` to `lr_end`.
- `batch_som`: per epoch, the weighted mean above. The Gaussian is separable on
  a rectangular grid, so smoothing costs $O(K(\text{rows}+\text{cols})D)$.
- `som_olp` (Ubukata): minimizes
  $\sum_{ij} p_{ij}\big(\lVert x_i - w_j\rVert^2 + \gamma\lVert v_i - r_j\rVert^2\big) + \lambda \sum_{ij} p_{ij}\log p_{ij}$
  with latent positions $v_i = \sum_j p_{ij} r_j$ taken from the previous
  memberships. `embedding` is $V$, `history` the objective. A latent
  position lies among the units, so $\lVert v_i - r_j \rVert^2$ is at most
  their squared extent, bounded by $4 \max_j \lVert r_j - \bar r \rVert^2$;
  $\gamma$ times that bound must be at most $10^{300}$, as the squared norms
  of the data must be, so that the costs stay finite. A larger $\gamma$
  raises an error. The latent costs are computed from the unit coordinates
  centered after subtracting the first unit, as distances are from centered
  data, so their rounding follows that extent, not the units' distance from
  the origin: coincident units cost nothing wherever they are.

### Soft topographic vector quantization (`stvq`)

*Unreleased; planned for 0.5.0.*

STVQ assigns probabilities to discrete units
([Graepel, Burger & Obermayer, 1997](https://doi.org/10.1103/PhysRevE.56.3876)).
UbuKit uses the [normalized Gaussian formulation, equations 5–9](https://arxiv.org/pdf/2604.13622#page=2)
at fixed positive width $\sigma$ (`sigma`, in coordinate units) and
temperature $\lambda$ (`lam`, in squared data units). With $R$ the matrix
of unit coordinates and $W$ the prototypes, each row of $H$ sums to one.

$$
h_{jk} \propto \exp\!\left(-\frac{\lVert r_j-r_k\rVert^2}{2\sigma^2}\right),
\qquad c_{ij} = \sum_k h_{jk}\lVert x_i-w_k\rVert^2.
$$

Each iteration assigns probabilities $P$ by normalizing each row, then
updates the prototypes using weights $P H$.

$$
p_{ij} \propto \exp(-c_{ij}/\lambda), \qquad
w_k \leftarrow \frac{\sum_i (P H)_{ik} x_i}{\sum_i (P H)_{ik}}.
$$

`history` records $\sum_{ij} p_{ij} c_{ij} + \lambda \sum_{ij} p_{ij}\log p_{ij}$
at assignment, before the update. `membership` holds $P$. UbuKit chooses the
most probable unit as the label (lowest index on ties) and returns that
unit's coordinates in `embedding`. With `continuous=True` (`continuous: true`
in JavaScript), `embedding` is $P R$. Only the returned coordinates change.

For $\mu_j = \sum_k h_{jk} w_k$, the cost equals
$\lVert x_i-\mu_j\rVert^2 + \sum_k h_{jk}\lVert w_k\rVert^2 - \lVert\mu_j\rVert^2$.
The moments use a shifted origin within the prototype bounds so a
constant feature contributes exactly zero variance, even at low temperature.
Smoothing these moments and computing the update numerator as
$H^\top(P^\top X)$ avoids smoothing an entire matrix of distances or
probabilities, which would cost $O(N K^2)$. The transpose matters because
row normalization can make $H$ asymmetric. A rectangular grid uses two
one-dimensional kernels as in `batch_som`. Explicit coordinates use a
dense $K \times K$ kernel.

## Applying trained prototypes

`apply` runs a method's assignment on new data with the prototypes fixed,
kept exactly as given (they are never shifted to the data's centering and
back). The parameters that define the
assignment (`m`, `tau`, `alpha`, `beta`, `p`, `delta`, `sigma`, `lam`, `gamma`) have
no defaults, since only the trained ones are right; those that control its
computation (`max_iter` and `tol` for `som_olp`, `max_edges` for `rscm`,
`rmcm` and `rmcm2`) keep theirs. k-means takes the nearest prototype, `fcm`, `efcm`
and `rcm` their memberships of the distances, `som` and `batch_som` the
best-matching unit. `stvq` computes $P$ once with the trained `sigma` and
`lam` and takes the same `continuous` option as in fitting.
One assignment ends the run (`stop_reason` `"schedule"`).
The result's `history` holds the objective and is empty for `rcm`, `rscm`,
`rmcm`, `som` and `batch_som`. `rscm`, `rmcm` and `rmcm2` build the neighborhood
graph of the data given, so a point's memberships depend on the points
given with it.
`som_olp` iterates its memberships with $W$ fixed, from the distances alone,
as training's first iteration does:

$$
P_1 = \operatorname{softmin}(D/\lambda), \qquad
P_{t+1} = \operatorname{softmin}\big((D + \gamma\, \mathrm{dist}^2(P_t R, R))/\lambda\big),
$$

until no membership changes by more than `tol` (`"tol"`; never at the
first iteration) or after `max_iter` iterations (1000 by default, as the
memberships can settle slowly). Each point's update depends on it alone,
but the rule stops all points together, so a point's result can depend on
the points applied with it; and a small change can also be a slow
departure from an unstable point (one midway between two units), which a
smaller `tol` or more iterations would carry further. Every update minimizes the objective over $P$ for the latent
positions of the previous memberships, and those positions minimize it for
them, so `history` does not increase from the second iteration on (the
first lacks the latent term). The iteration can have several fixed points
and ends at the one its start leads to: for the points a map was trained
on, that need not be where training left them, whose memberships moved
together with $W$.

With fixed prototypes, the application computes $D$ once per input. Sending
new rows always replaces $D$, even when the row count stays the same and
the previous memberships still determine the latent positions.

## Metrics

- `ari`: adjusted Rand index (Hubert & Arabie, 1985), from exact integer pair counts.
- `ami`: adjusted mutual information (Vinh, Epps & Bailey, 2010) with the exact
  hypergeometric expectation; `average` selects the entropy normalization.
  Each expectation sum runs over $n_{ij}$ within $\sqrt{35\min(a_i, b_j)}$ of
  its mean $a_i b_j / N$; by Hoeffding's inequality the omitted probability
  mass is below $2e^{-70}$, so the value equals the full sum to rounding. The
  log-factorials come from one table of $\log t!$, $t = 0..N$.
- `trustworthiness(X, Y, k)` (Venna & Kaski, 2001):
  $1 - \frac{2}{Nk(2N-3k-1)} \sum_i \sum_{j \in U_k(i)} (r_{ij} - k)$, where
  $U_k(i)$ are the $k$ nearest neighbors of $i$ in $Y$ that are not among its
  $k$ nearest in $X$ and $r_{ij}$ is the rank of $j$ in $X$.
  `continuity(X, Y, k)` is `trustworthiness(Y, X, k)`. Distances use direct
  differences and ties are ordered by sample index, so grid embeddings are exact.
  Given a list of $k$, both rank the neighbors of the largest once: sorted by
  (distance, index), its first $k$ are the $k$ nearest for every smaller $k$.
  `Neighborhood(X)` holds the squared distances of $X$, computed once, and
  either metric takes it in place of $X$ (or $Y$) with the same values, so
  scoring many embeddings of the same $X$ does not compute them again.

### Neighbor overlap and joint evaluation

*Unreleased; planned for 0.5.0.*

Let $A_i(k)$ and $B_i(k)$ be the first $k$ neighbors of point $i$ in $X$
and $Y$, respectively. The point itself is excluded. Equal distances
are ordered by row index, including on maps with coincident points.

- `knn_recall(X, Y, k)` is $Q(k) = \sum_i |A_i(k) \cap B_i(k)| / (Nk)$.
  For an unchanged neighborhood it is 1.
- `lcmc(X, Y, k)` is the local continuity meta-criterion
  ([Chen & Buja, 2009](https://doi.org/10.1198/jasa.2009.0111)).
  It subtracts the expected overlap of independent random neighborhoods,
  $Q(k) - k/(N-1)$. It can be negative.
- `neighborhood_scores(X, Y, k)` returns a dictionary (a JavaScript object)
  with `trustworthiness`, `continuity`, `knn_recall` (`knnRecall`) and
  `lcmc`. Use it when several scores are needed. Both spaces supply
  their distances and neighbors once per block. A pair enters the
  overlap at the larger of its two ranks, so the ranks for the
  trustworthiness penalty also give all the overlaps.

These calls default to $k=5$. Individual overlap scores allow
$1 \le k < N$. The joint call follows trustworthiness and continuity,
$1 \le k < N/2$. Each score is a number for an integer and an array in
input order for a non-empty list of integers, including repeated entries.
The largest neighborhood supplies all the smaller ones.

### Distance rank correlations

*Unreleased; planned for 0.5.0.*

Each score is the Pearson correlation of two vectors of ranks (Spearman's
$\rho$). Tied distances receive the mean of their ranks. Each unordered
pair contributes once. All three scores lie in $[-1,1]$ and raise
`ValueError` / `RangeError` if either side has fewer than two distinct
distances. The [AnchorMap benchmark](https://github.com/jacobgil/anchormap/tree/main/bench)
uses these three comparisons of global structure. UbuKit uses all eligible
pairs, with no random sampling.

- `distance_spearman(X, Y)` compares Euclidean distances between points.
  Squared distances give the same order.
- `centroid_spearman(X, Y, labels)` first takes the mean of each labeled
  class in each space, then compares distances between the means. Supply
  raw matrices with one label per row and at least three classes. Only
  class pairs need to be ranked.
- `demap(X, Y, k=10)` compares graph distances in $X$ with Euclidean
  distances in $Y$. Connect two points if either is among the other's
  $k$ nearest neighbors in $X$. Give each undirected edge its Euclidean
  length, including zero for duplicates, and sum lengths along shortest
  paths. Keep only pairs connected by a path and rank both vectors on
  that subset. Use one integer $1 \le k < N$.
  [Moon et al. (2019)](https://pmc.ncbi.nlm.nih.gov/articles/PMC7073148/)
  use clean reference data for $X$ and an embedding of noisy data for $Y$.
  Using the observed data as the reference measures preservation of
  their graph distances.

### Reusing work

*Unreleased; planned for 0.5.0.*

All embedding scores except the class-mean score accept a
`Neighborhood` on either side. It snapshots squared distances (8 $N^2$
bytes). It keeps further arrays only as requested.

- The largest neighbor list built so far holds $Nk_{max}$ 32-bit indices.
- Each set of pair ranks holds up to $N(N-1)/2$ doubles. Euclidean ranks
  can serve both distance Spearman and the map side of DEMaP when all
  pairs are reachable. The reference keeps geodesic ranks for only the
  latest graph size $k$, plus pair indices for disconnected graphs.

Changing a source array leaves its snapshot unchanged. Build a new one
for changed points. Plain inputs leave no cache, and local scores process
their distances in blocks (one row in JavaScript). All-pair rank
correlations take quadratic memory even for plain inputs. See
[the worked example](recipes.md#scoring-several-embeddings).

## TPE

Multivariate Tree-structured Parzen Estimator (Bergstra et al., 2011; Falkner
et al., 2018). After `n_startup` random trials, the best `gamma` fraction and
the rest are modeled by Parzen mixtures with one component per trial (all
dimensions together) plus a wide prior. Numeric kernels are truncated normals
on $[0, 1]$ whose width is the larger gap to the neighboring centers;
categorical kernels put $1 - \varepsilon$ on the observed option. The best of
`n_candidates` samples from $l(x)$ by $l(x)/g(x)$ is proposed.

Every ask draws from a random stream fixed
by the seed and the number of trials told: the first ask after a tell starts
the stream of the new count, and further asks continue it. A search
therefore resumes from its trials: a `TPE` with the same space (its
dimensions in the same order), settings and seed (the one given, or the one
drawn when none is, kept in `seed` and in the result), told the same trials
in the same order, asks what the search asked first after its last tell. An
ask that is not told leaves no trace once the next trial is told. Nothing is
promised across languages, versions or platforms.
