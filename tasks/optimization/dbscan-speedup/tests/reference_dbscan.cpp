// The exact sequential reference for 2D DBSCAN that the grade's reference labels come from.
//
// Single-threaded and deliberately simple. It follows dbscan-torch's contract: a point is core when
// at least min_samples points (itself included) satisfy the float32 test dx*dx + dy*dy <= eps*eps,
// computed without fused multiply-add (it is compiled with -ffp-contract=off); clusters are the
// connected components of the core points; a border point joins the cluster of its nearest core
// point, an exact tie going to the core point with the smallest input index; noise is -1; cluster
// ids are dense, in no particular order.
//
// I/O is raw little-endian binary:
//   reference_dbscan <points_f32> <n> <eps> <min_samples> <labels_i32_out> [core_u8_out] [dims]
// The input holds n*dims float32 values, interleaved. dims is 2 (the default) or 3. In 2D the z
// stream is all zero, and the three-term distance equals the two-term one exactly.
//
// Build: g++ -O2 -std=c++17 -ffp-contract=off -o reference_dbscan reference_dbscan.cpp

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr int32_t kNoise = -1;

struct Key {
  int64_t kx, ky, kz;
  bool operator==(const Key& o) const {
    return kx == o.kx && ky == o.ky && kz == o.kz;
  }
};

struct KeyHash {
  size_t operator()(const Key& k) const {
    return std::hash<int64_t>()(
        (k.kx * 0x9E3779B97F4A7C15ll ^ k.ky) * 0xC2B2AE3D27D4EB4Fll ^ k.kz);
  }
};

// Sequential union-find, path compression, min-root union.
struct UnionFind {
  std::vector<int32_t> parent;
  explicit UnionFind(int32_t n) : parent(n) {
    for (int32_t i = 0; i < n; ++i) parent[i] = i;
  }
  int32_t find(int32_t x) {
    int32_t root = x;
    while (parent[root] != root) root = parent[root];
    while (parent[x] != root) {
      int32_t next = parent[x];
      parent[x] = root;
      x = next;
    }
    return root;
  }
  void unite(int32_t a, int32_t b) {
    a = find(a);
    b = find(b);
    if (a == b) return;
    parent[std::max(a, b)] = std::min(a, b);
  }
};

}  // namespace

int main(int argc, char** argv) {
  if (argc < 6 || argc > 8) {
    std::fprintf(stderr,
                 "usage: reference_dbscan <points_f32> <n> <eps> <min_samples> <out> "
                 "[core_out] [dims]\n");
    return 2;
  }
  const int dims = (argc == 8) ? std::atoi(argv[7]) : 2;
  if (dims != 2 && dims != 3) return 2;
  const char* in_path = argv[1];
  const int64_t n = std::atoll(argv[2]);
  const float eps = static_cast<float>(std::atof(argv[3]));
  const int64_t min_samples = std::atoll(argv[4]);
  const char* out_path = argv[5];
  if (n < 0 || eps <= 0.0f || min_samples < 1) return 2;

  std::vector<float> xs(n), ys(n), zs(n, 0.0f);
  {
    std::FILE* f = std::fopen(in_path, "rb");
    if (!f) return 3;
    std::vector<float> buf(static_cast<size_t>(dims) * n);
    if (std::fread(buf.data(), sizeof(float), dims * n, f) !=
        static_cast<size_t>(dims * n)) {
      std::fclose(f);
      return 3;
    }
    std::fclose(f);
    for (int64_t i = 0; i < n; ++i) {
      xs[i] = buf[dims * i];
      ys[i] = buf[dims * i + 1];
      if (dims == 3) zs[i] = buf[dims * i + 2];
    }
  }

  // Algorithm wall time (excluding file I/O) is printed to stdout in ms.
  // Nothing in a grade reads it.
  const auto algo_t0 = std::chrono::steady_clock::now();

  std::vector<int32_t> labels(n, kNoise);
  std::vector<uint8_t> core_flags(n, 0);
  if (n > 0) {
    const float inv_r =
        static_cast<float>(std::sqrt(dims == 3 ? 3.0 : 2.0)) / eps;
    const float eps_sq = eps * eps;
    const int64_t dz_lo = (dims == 3) ? -2 : 0;
    const int64_t dz_hi = (dims == 3) ? 2 : 0;

    // Cell membership. int64 cell coords: no overflow concerns in the
    // reference regardless of input range.
    std::unordered_map<Key, std::vector<int32_t>, KeyHash> cells;
    std::vector<Key> key_of(n);
    for (int64_t i = 0; i < n; ++i) {
      Key k{static_cast<int64_t>(std::floor(xs[i] * inv_r)),
            static_cast<int64_t>(std::floor(ys[i] * inv_r)),
            (dims == 3) ? static_cast<int64_t>(std::floor(zs[i] * inv_r))
                        : 0};
      key_of[i] = k;
      cells[k].push_back(static_cast<int32_t>(i));
    }

    auto for_window = [&](const Key& k, auto&& fn) {
      for (int64_t dx = -2; dx <= 2; ++dx) {
        for (int64_t dy = -2; dy <= 2; ++dy) {
          for (int64_t dz = dz_lo; dz <= dz_hi; ++dz) {
            auto it = cells.find(Key{k.kx + dx, k.ky + dy, k.kz + dz});
            if (it != cells.end()) fn(it->second);
          }
        }
      }
    };

    // Core marking, grid-DBSCAN shortcuts (semantics-preserving when every
    // same-cell pair passes the float32 eps test):
    //   - a cell with >= min_samples members is fully core;
    //   - otherwise each member starts its count at the cell size (own
    //     cell counted without distance tests) and scans the other 24
    //     window cells with early exit at min_samples.
    std::vector<uint8_t> is_core(n, 0);
    for (const auto& entry : cells) {
      const std::vector<int32_t>& members = entry.second;
      if (static_cast<int64_t>(members.size()) >= min_samples) {
        for (int32_t i : members) is_core[i] = 1;
        continue;
      }
      for (int32_t i : members) {
        const float xi = xs[i], yi = ys[i], zi = zs[i];
        int64_t cnt = static_cast<int64_t>(members.size());
        for (int64_t dx = -2; dx <= 2 && cnt < min_samples; ++dx) {
          for (int64_t dy = -2; dy <= 2 && cnt < min_samples; ++dy) {
          for (int64_t dz = dz_lo; dz <= dz_hi && cnt < min_samples; ++dz) {
            if (dx == 0 && dy == 0 && dz == 0) continue;
            auto it = cells.find(Key{entry.first.kx + dx, entry.first.ky + dy,
                                     entry.first.kz + dz});
            if (it == cells.end()) continue;
            for (int32_t j : it->second) {
              const float ex = xs[j] - xi, ey = ys[j] - yi,
                          ez = zs[j] - zi;
              if (ex * ex + ey * ey + ez * ez <= eps_sq) {
                if (++cnt >= min_samples) break;
              }
            }
          }
          }
        }
        if (cnt >= min_samples) is_core[i] = 1;
      }
    }

    core_flags.assign(is_core.begin(), is_core.end());

    // Components via the cell-level reduction (equivalent to point-level
    // under admissibility): same-cell cores are one component; two cells
    // join iff any core-core pair across them passes the float32 test
    // (first hit wins, early exit).
    std::vector<Key> cell_keys;
    std::unordered_map<Key, int32_t, KeyHash> cell_index;
    cell_keys.reserve(cells.size());
    for (const auto& entry : cells) {
      cell_index.emplace(entry.first, static_cast<int32_t>(cell_keys.size()));
      cell_keys.push_back(entry.first);
    }
    std::vector<std::vector<int32_t>> core_in_cell(cell_keys.size());
    for (size_t c = 0; c < cell_keys.size(); ++c) {
      for (int32_t i : cells[cell_keys[c]]) {
        if (is_core[i]) core_in_cell[c].push_back(i);
      }
    }
    UnionFind uf(static_cast<int32_t>(cell_keys.size()));
    for (size_t c = 0; c < cell_keys.size(); ++c) {
      if (core_in_cell[c].empty()) continue;
      const Key k = cell_keys[c];
      for (int64_t dx = -2; dx <= 2; ++dx) {
        for (int64_t dy = -2; dy <= 2; ++dy) {
        for (int64_t dz = dz_lo; dz <= dz_hi; ++dz) {
          if (dx == 0 && dy == 0 && dz == 0) continue;
          auto it = cell_index.find(Key{k.kx + dx, k.ky + dy, k.kz + dz});
          if (it == cell_index.end()) continue;
          const int32_t nc = it->second;
          if (nc <= static_cast<int32_t>(c)) continue;  // each pair once
          if (core_in_cell[nc].empty()) continue;
          if (uf.find(static_cast<int32_t>(c)) == uf.find(nc)) continue;
          bool found = false;
          for (int32_t i : core_in_cell[c]) {
            const float xi = xs[i], yi = ys[i], zi = zs[i];
            for (int32_t j : core_in_cell[nc]) {
              const float ex = xs[j] - xi, ey = ys[j] - yi,
                          ez = zs[j] - zi;
              if (ex * ex + ey * ey + ez * ez <= eps_sq) {
                found = true;
                break;
              }
            }
            if (found) break;
          }
          if (found) uf.unite(static_cast<int32_t>(c), nc);
        }
        }
      }
    }

    // Dense ids in order of first appearance (input order) of each
    // cell-component root among core points.
    std::vector<int32_t> root_to_id(cell_keys.size(), kNoise);
    int32_t next_id = 0;
    for (int64_t i = 0; i < n; ++i) {
      if (!is_core[i]) continue;
      const int32_t r = uf.find(cell_index[key_of[i]]);
      if (root_to_id[r] == kNoise) root_to_id[r] = next_id++;
      labels[i] = root_to_id[r];
    }

    // Border assignment: nearest core, exact ties to smallest input index.
    for (int64_t i = 0; i < n; ++i) {
      if (is_core[i]) continue;
      const float xi = xs[i], yi = ys[i], zi = zs[i];
      float best_d2 = eps_sq;
      int32_t best_j = -1;
      for_window(key_of[i], [&](const std::vector<int32_t>& members) {
        for (int32_t j : members) {
          if (!is_core[j]) continue;
          const float ex = xs[j] - xi, ey = ys[j] - yi, ez = zs[j] - zi;
          const float d2 = ex * ex + ey * ey + ez * ez;
          if (d2 > eps_sq) continue;
          if (best_j < 0 || d2 < best_d2 || (d2 == best_d2 && j < best_j)) {
            best_d2 = d2;
            best_j = j;
          }
        }
      });
      if (best_j >= 0) labels[i] = labels[best_j];
    }
  }

  const auto algo_t1 = std::chrono::steady_clock::now();
  std::printf(
      "%.3f\n",
      std::chrono::duration<double, std::milli>(algo_t1 - algo_t0).count());

  std::FILE* f = std::fopen(out_path, "wb");
  if (!f) return 3;
  const size_t wrote =
      std::fwrite(labels.data(), sizeof(int32_t), labels.size(), f);
  std::fclose(f);
  if (wrote != labels.size()) return 3;
  if (argc >= 7) {
    std::FILE* fm = std::fopen(argv[6], "wb");
    if (!fm) return 3;
    const size_t wm =
        std::fwrite(core_flags.data(), 1, core_flags.size(), fm);
    std::fclose(fm);
    if (wm != core_flags.size()) return 3;
  }
  return 0;
}
