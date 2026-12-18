// C ABI for geometry.py. Distances in metres, rotations row-major, doubles throughout.
#include <algorithm>
#include <array>
#include <cmath>
#include <mutex>
#include <numeric>
#include <vector>

namespace {
using V = std::array<double, 3>;
using Ids = std::vector<int>;
double sq(double x) { return x * x; }
double length(V x) { return std::sqrt(sq(x[0]) + sq(x[1]) + sq(x[2])); }
V sub(V a, V b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
struct Bounds {
  V lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY, -INFINITY, -INFINITY};
  void add(V p) {
    for (int i = 0; i < 3; ++i) {
      lo[i] = std::min(lo[i], p[i]);
      hi[i] = std::max(hi[i], p[i]);
    }
  }
  double gap(const Bounds &b) const {
    V d;
    for (int i = 0; i < 3; ++i)
      d[i] = std::max({0., lo[i] - b.hi[i], b.lo[i] - hi[i]});
    return length(d);
  }
};
struct Box {
  V c, h;
  double r[9];
  bool rotated;
  Bounds bounds;
  explicit Box(const double *p) : c{p[0], p[1], p[2]}, h{p[3], p[4], p[5]}, rotated(p[15] != 0) {
    std::copy_n(p + 6, 9, r);
    for (int i = 0; i < 3; ++i) {
      double e = 0;
      for (int j = 0; j < 3; ++j)
        e += std::abs(r[3 * i + j]) * h[j];
      bounds.lo[i] = c[i] - e;
      bounds.hi[i] = c[i] + e;
    }
  }
  V local(V point) const {
    V a = sub(point, c);
    if (!rotated)
      return a;
    V x;
    for (int i = 0; i < 3; ++i)
      x[i] = std::fma(a[2], r[i + 6], std::fma(a[1], r[i + 3], a[0] * r[i]));
    return x;
  }
  double sdf(V point, V *normal = nullptr) const {
    V x = local(point), q, out;
    for (int i = 0; i < 3; ++i) {
      q[i] = std::abs(x[i]) - h[i];
      out[i] = std::max(q[i], 0.);
    }
    int axis = q[1] > q[0] ? 1 : 0;
    if (q[2] > q[axis])
      axis = 2;
    double d = length(out);
    if (normal) {
      V n{};
      if (d > 0) {
        for (int i = 0; i < 3; ++i)
          n[i] = std::copysign(out[i], x[i]) / std::max(d, 1e-9);
      } else
        n[axis] = x[axis] < 0 ? -1 : 1;
      for (int i = 0; i < 3; ++i)
        (*normal)[i] = r[3 * i] * n[0] + r[3 * i + 1] * n[1] + r[3 * i + 2] * n[2];
    }
    return d + std::min(q[axis], 0.);
  }
};
struct Node {
  Bounds bounds;
  int begin, end, left = -1, right = -1;
};
struct Cell {
  V centre{};
  double distance = INFINITY;
};
struct Scene {
  std::vector<Box> boxes;
  Ids ids;
  std::vector<Node> nodes;
  std::vector<Cell> grid;
  double step;
  std::mutex guard;
  Scene(int n, const double *data, int mode, double resolution) : ids(n), step(resolution) {
    boxes.reserve(n);
    for (int i = 0; i < n; ++i)
      boxes.emplace_back(data + 16 * i);
    std::iota(ids.begin(), ids.end(), 0);
    if (mode && n)
      build(0, n);
    if (mode == 2)
      grid.resize(32768);
  }
  int build(int begin, int end) {
    int k = nodes.size();
    Node node{{}, begin, end};
    Bounds centres;
    for (int i = begin; i < end; ++i) {
      const Box &b = boxes[ids[i]];
      node.bounds.add(b.bounds.lo);
      node.bounds.add(b.bounds.hi);
      centres.add(b.c);
    }
    nodes.push_back(node);
    if (end - begin > 8) {
      V span = sub(centres.hi, centres.lo);
      int axis = std::max_element(span.begin(), span.end()) - span.begin();
      int mid = (begin + end) / 2;
      std::nth_element(ids.begin() + begin, ids.begin() + mid, ids.begin() + end,
                       [&](int a, int b) { return boxes[a].c[axis] < boxes[b].c[axis]; });
      int l = build(begin, mid), r = build(mid, end);
      nodes[k].left = l;
      nodes[k].right = r;
    }
    return k;
  }
  void candidates(int k, const Bounds &q, double threshold, Ids &result) const {
    const Node &node = nodes[k];
    if (node.bounds.gap(q) > threshold)
      return;
    if (node.left < 0)
      result.insert(result.end(), ids.begin() + node.begin, ids.begin() + node.end);
    else {
      candidates(node.left, q, threshold, result);
      candidates(node.right, q, threshold, result);
    }
  }
  double nearest(int k, V p, double best) const {
    const Node &node = nodes[k];
    if (node.left < 0) {
      for (int i = node.begin; i < node.end; ++i)
        best = std::min(best, boxes[ids[i]].sdf(p));
    } else {
      int l = node.left, r = node.right;
      double a = nodes[l].bounds.gap({p, p}), b = nodes[r].bounds.gap({p, p});
      if (b < a) {
        std::swap(l, r);
        std::swap(a, b);
      }
      // Inside overlapping bounds, visit all potential negative distances.
      if (a <= std::max(0., best))
        best = nearest(l, p, best);
      if (b <= std::max(0., best))
        best = nearest(r, p, best);
    }
    return best;
  }
  bool clear(V c, double threshold) {
    // Lazy ESDF samples, direct-mapped cache. Outside the scene use ordinary BVH.
    if (nodes[0].bounds.gap({c, c}) > 0)
      return false;
    V p;
    unsigned hash = 0;
    for (int i = 0; i < 3; ++i) {
      double cell = std::round(c[i] / step);
      if (!(std::abs(cell) < 1e9))
        return false;
      hash = hash * 73856093u + unsigned(int(cell));
      p[i] = cell * step;
    }
    std::lock_guard<std::mutex> lock(guard);
    Cell &entry = grid[hash % grid.size()];
    if (entry.centre != p || entry.distance == INFINITY)
      entry = {p, nearest(0, p, INFINITY)};
    // The minimum of 1-Lipschitz signed box distances is 1-Lipschitz.
    return entry.distance - length(sub(p, c)) > threshold;
  }
};
struct Hit {
  double d;
  int i;
};
int query(Scene &s, int count, const double *points, const double *sphere, double limit,
          double *rows) {
  V c{sphere[0], sphere[1], sphere[2]};
  double reach = limit + sphere[3] + 1e-10;
  if (!s.grid.empty() && s.clear(c, reach))
    return 0;
  auto point = [&](int j) -> V { return {points[j * 3], points[j * 3 + 1], points[j * 3 + 2]}; };
  Bounds bounds;
  for (int i = 0; i < count; ++i)
    bounds.add(point(i));
  Ids subset;
  if (!s.nodes.empty()) {
    s.candidates(0, bounds, limit + 1e-10, subset);
    std::sort(subset.begin(), subset.end());
  }
  std::vector<Hit> hits;
  int n = 0;
  for (int id : s.nodes.empty() ? s.ids : subset) {
    const Box &box = s.boxes[id];
    if (box.bounds.gap(bounds) > limit + 1e-10 || box.sdf(c) > reach)
      continue;
    hits.clear();
    for (int j = 0; j < count; ++j) {
      double d = box.sdf(point(j));
      if (d < limit)
        hits.push_back({d, j});
    }
    int start = n;
    for (int k = 0; k < 3; ++k) {
      int index = -1;
      double best = limit;
      bool tie = false;
      for (const auto &hit : hits) {
        if (hit.d > best)
          continue;
        bool skip = false;
        for (int prev = start; prev < n; ++prev)
          if (length(sub(point(hit.i), point(int(rows[prev * 6 + 1])))) < 0.04)
            skip = true;
        if (skip)
          continue;
        tie = hit.d == best;
        best = hit.d;
        index = hit.i;
      }
      if (index < 0)
        break;
      // Let the reference handle np.argsort's platform-dependent ordering of ties.
      if (tie) {
        n = start;
        rows[n * 6] = id;
        rows[n * 6 + 1] = -1;
        ++n;
        break;
      }
      V normal;
      box.sdf(point(index), &normal);
      double *out = rows + 6 * n++;
      out[0] = id;
      out[1] = index;
      out[2] = best;
      std::copy_n(normal.begin(), 3, out + 3);
    }
  }
  return n;
}
} // namespace

extern "C" {
Scene *tpg_create(int n, const double *data, int mode, double resolution) {
  try {
    return new Scene(n, data, mode, resolution);
  } catch (...) {
    return nullptr;
  }
}
void tpg_destroy(Scene *scene) { delete scene; }
int tpg_query(Scene *s, int n, const double *p, const double *sphere, double limit, double *out) {
  try {
    return query(*s, n, p, sphere, limit, out);
  } catch (...) {
    return -1;
  }
}
}

namespace {
// A cloud is fixed in object coordinates. Share one decreasing upper bound
// across ALL points of a link, since only the single closest pair contributes.
struct Sample {
  V p;
  int index;
};
struct Pair {
  double d2;
  int i = -1, j = -1;
  bool tie = false;
};
struct Cloud {
  std::vector<Sample> samples;
  std::vector<Node> nodes;
  Cloud(int n, const double *xyz) {
    samples.reserve(n);
    for (int i = 0; i < n; ++i)
      samples.push_back({{xyz[i * 3], xyz[i * 3 + 1], xyz[i * 3 + 2]}, i});
    if (n)
      build(0, n);
  }
  int build(int begin, int end) {
    Node node{{}, begin, end};
    for (int i = begin; i < end; ++i)
      node.bounds.add(samples[i].p);
    int k = nodes.size();
    nodes.push_back(node);
    if (end - begin > 16) {
      V span = sub(node.bounds.hi, node.bounds.lo);
      int axis = std::max_element(span.begin(), span.end()) - span.begin();
      int mid = (begin + end) / 2;
      std::nth_element(samples.begin() + begin, samples.begin() + mid, samples.begin() + end,
                       [axis](const Sample &a, const Sample &b) { return a.p[axis] < b.p[axis]; });
      int l = build(begin, mid), r = build(mid, end);
      nodes[k].left = l;
      nodes[k].right = r;
    }
    return k;
  }
  double lower(int k, V p) const {
    const auto &b = nodes[k].bounds;
    double d = 0;
    for (int i = 0; i < 3; ++i)
      d += sq(std::max({b.lo[i] - p[i], p[i] - b.hi[i], 0.}));
    return d;
  }
  void search(int k, int i, V p, Pair &best) const {
    const Node &node = nodes[k];
    if (node.left < 0) {
      for (int a = node.begin; a < node.end; ++a) {
        const auto &sample = samples[a];
        V delta = sub(p, sample.p);
        double d = sq(delta[0]) + sq(delta[1]) + sq(delta[2]);
        if (d < best.d2) {
          // scipy compares square roots for argmin, so a rounded tie
          // between link points should also go to the reference.
          bool tie = best.i >= 0 && std::sqrt(best.d2) == std::sqrt(d);
          best = {d, i, sample.index, tie};
        } else if (d == best.d2 && best.i >= 0)
          best.tie = true;
      }
    } else {
      int l = node.left, r = node.right;
      double a = lower(l, p), b = lower(r, p);
      if (b < a) {
        std::swap(l, r);
        std::swap(a, b);
      }
      if (a <= best.d2)
        search(l, i, p, best);
      if (b <= best.d2)
        search(r, i, p, best);
    }
  }
};
} // namespace

extern "C" {
Cloud *tpg_cloud_create(int n, const double *data) {
  try {
    return new Cloud(n, data);
  } catch (...) {
    return nullptr;
  }
}
void tpg_cloud_destroy(Cloud *cloud) { delete cloud; }
int tpg_cloud_query(const Cloud *cloud, int n, const double *local, double bound, double *out) {
  Pair best{bound * bound};
  if (cloud->nodes.empty())
    return -1;
  for (int i = 0; i < n; ++i) {
    V p{local[i * 3], local[i * 3 + 1], local[i * 3 + 2]};
    if (cloud->lower(0, p) <= best.d2)
      cloud->search(0, i, p, best);
  }
  if (best.tie)
    return -2;
  out[0] = best.j;
  out[1] = std::sqrt(best.d2);
  return best.i;
}
}

// Dynamic self-collisions. Each group has one moving geom and a list of obstacle
// geoms. Match scipy's Euclidean nearest sample *before* subtracting its radius,
// then choose the lowest adjusted score across moving samples. A radius-aware
// nearest-neighbour search would be a different collision model.
extern "C" int tpg_robot(int n, const int *offset, const double *radius, const double *points,
                         double *spheres, int groups, const int *pairs, const int *obstacles,
                         const double *limits, double *hits) {
  auto point = [&](int i) -> V { return {points[3 * i], points[3 * i + 1], points[3 * i + 2]}; };
  try {
    std::vector<Bounds> boxes(n);
    for (int g = 0; g < n; ++g) {
      V centre{};
      for (int i = offset[g]; i < offset[g + 1]; ++i) {
        V p = point(i);
        boxes[g].add(p);
        for (int j = 0; j < 3; ++j)
          centre[j] += p[j];
      }
      for (double &x : centre)
        x /= offset[g + 1] - offset[g];
      double d2 = 0;
      for (int i = offset[g]; i < offset[g + 1]; ++i) {
        V d = sub(point(i), centre);
        d2 = std::max(d2, sq(d[0]) + sq(d[1]) + sq(d[2]));
      }
      std::copy_n(centre.begin(), 3, spheres + 4 * g);
      spheres[4 * g + 3] = std::sqrt(d2);
    }
    int count = 0;
    for (int k = 0; k < groups; ++k) {
      const int *pair = pairs + 3 * k;
      int g = pair[0];
      double max_r = 0;
      double gap = INFINITY;
      for (int a = pair[1]; a < pair[2]; ++a) {
        int b = obstacles[a];
        max_r = std::max(max_r, radius[b]);
        gap = std::min(gap, boxes[g].gap(boxes[b]));
      }
      double limit = limits[k] + radius[g];
      if (gap > limit + max_r + 1e-10)
        continue;
      double score = INFINITY;
      int i1 = -1, i2 = -1, owner = -1;
      double distance = 0;
      bool tied = false;
      for (int i = offset[g]; i < offset[g + 1]; ++i) {
        V p = point(i);
        double best = sq(std::min(limit, score) + max_r + 1e-10);
        int index = -1, geom = -1;
        bool tie = false;
        for (int a = pair[1]; a < pair[2]; ++a) {
          int b = obstacles[a];
          if (boxes[b].gap({p, p}) > std::sqrt(best) + 1e-10)
            continue;
          for (int j = offset[b]; j < offset[b + 1]; ++j) {
            V d = sub(p, point(j));
            double d2 = sq(d[0]) + sq(d[1]) + sq(d[2]);
            if (d2 < best) {
              best = d2;
              index = j;
              geom = b;
              tie = false;
            } else if (d2 == best)
              tie = true;
          }
        }
        if (index < 0)
          continue;
        double d = std::sqrt(best);
        // scipy's choice between equal-distance obstacle samples can change
        // both the score and normal. Retry the self pass on any relevant tie.
        if (tie && d - max_r <= std::min(score, limit))
          tied = true;
        if (d - radius[geom] < score) {
          distance = d;
          score = d - radius[geom];
          i1 = i;
          i2 = index;
          owner = geom;
        }
      }
      if (tied)
        return -1;
      if (i1 < 0 || distance - radius[g] - radius[owner] >= limits[k])
        continue;
      auto *row = hits + 5 * count++;
      row[0] = k;
      row[1] = i1;
      row[2] = i2;
      row[3] = owner;
      row[4] = distance;
    }
    return count;
  } catch (...) {
    return -1;
  }
}
