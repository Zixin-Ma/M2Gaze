// Ordered image-cell traversal with conservative camera-Z block bounds.
// Cells create their two triangles on demand; no exterior mesh is stored.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

struct Vec {
    double x, y, z;
};
static Vec sub(Vec a, Vec b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static Vec cross(Vec a, Vec b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static double dot(Vec a, Vec b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static bool halfspace(double a, double b, double &lo, double &hi) {
    if (std::abs(b) < 1e-14)
        return a >= -1e-10;
    double t = -a / b;
    if (b > 0)
        lo = std::max(lo, t);
    else
        hi = std::min(hi, t);
    return lo <= hi + 1e-10;
}
struct Node {
    int level, x, y;
    double lo, hi;
};
struct Surface {
    const float *z, *lower, *upper;
    const uint8_t *cells;
    const int64_t *offset;
    const int32_t *widths, *heights;
    const double *ki;
    int w, h, levels;
    Vec point(int x, int y) const {
        double d = z[y * w + x];
        return {(ki[0] * x + ki[1] * y + ki[2]) * d, (ki[3] * x + ki[4] * y + ki[5]) * d,
                (ki[6] * x + ki[7] * y + ki[8]) * d};
    }
};
static bool clip(double au, double bu, double av, double bv, Vec o, Vec d, double x0, double y0,
                 double x1, double y1, double &lo, double &hi) {
    return halfspace(o.z - 1e-8, d.z, lo, hi) && halfspace(au - x0 * o.z, bu - x0 * d.z, lo, hi) &&
           halfspace(x1 * o.z - au, x1 * d.z - bu, lo, hi) &&
           halfspace(av - y0 * o.z, bv - y0 * d.z, lo, hi) &&
           halfspace(y1 * o.z - av, y1 * d.z - bv, lo, hi);
}
static double triangle(Vec o, Vec d, Vec p, Vec q, Vec r, Vec &normal) {
    Vec e1 = sub(q, p), e2 = sub(r, p), c = cross(d, e2);
    double det = dot(e1, c);
    if (std::abs(det) < 1e-12)
        return INFINITY;
    Vec delta = sub(o, p);
    double u = dot(delta, c) / det;
    Vec cc = cross(delta, e1);
    double v = dot(d, cc) / det;
    if (u < -1e-9 || v < -1e-9 || u + v > 1 + 1e-9)
        return INFINITY;
    normal = cross(e1, e2);
    return dot(e2, cc) / det;
}
#ifdef _WIN32
#define DEPTH_EXPORT __declspec(dllexport)
#else
#define DEPTH_EXPORT __attribute__((visibility("default")))
#endif
extern "C" DEPTH_EXPORT void
depth_cast(const float *z, const uint8_t *cells, int w, int h, const float *lower,
           const float *upper, const int64_t *offset, const int32_t *widths, const int32_t *heights,
           int levels, const double *k, const double *ki, const double *origins,
           const double *directions, int n, double near_t, const double *limits, int block_skip,
           double *distances, int64_t *pixel_cells, double *normals, int64_t *counters) {
    Surface s{z, lower, upper, cells, offset, widths, heights, ki, w, h, levels};
    for (int ray = 0; ray < n; ++ray) {
        Vec o{origins[0], origins[1], origins[2]};
        Vec d{directions[3 * ray], directions[3 * ray + 1], directions[3 * ray + 2]};
        double au = k[0] * o.x + k[1] * o.y + k[2] * o.z, bu = k[0] * d.x + k[1] * d.y + k[2] * d.z;
        double av = k[3] * o.x + k[4] * o.y + k[5] * o.z, bv = k[3] * d.x + k[4] * d.y + k[5] * d.z;
        double best = limits[ray], lo = near_t, hi = best;
        int64_t chosen = -1;
        Vec bestnormal{0, 0, 0};
        int64_t visits = 0, skips = 0, leaves = 0, tests = 0;
        std::vector<Node> stack;
        stack.reserve(64);
        if (clip(au, bu, av, bv, o, d, 0, 0, w - 1, h - 1, lo, hi))
            stack.push_back({levels - 1, 0, 0, lo, hi});
        while (!stack.empty()) {
            Node node = stack.back();
            stack.pop_back();
            ++visits;
            if (node.lo > best + 1e-9)
                continue;
            node.hi = std::min(node.hi, best);
            int64_t index = offset[node.level] + int64_t(node.y) * widths[node.level] + node.x;
            double low = lower[index], high = upper[index];
            if (!std::isfinite(low)) {
                ++skips;
                continue;
            }
            double za = o.z + d.z * node.lo, zb = o.z + d.z * node.hi;
            double eps = 1e-6 * std::max(1., std::max(std::abs(low), std::abs(high)));
            if (block_skip && (std::max(za, zb) < low - eps || std::min(za, zb) > high + eps)) {
                ++skips;
                continue;
            }
            if (node.level == 0) {
                ++leaves;
                int x = node.x, y = node.y;
                uint8_t valid = cells[y * (w - 1) + x];
                if (!valid)
                    continue;
                Vec a = s.point(x, y), b = s.point(x + 1, y), c = s.point(x, y + 1),
                    dd = s.point(x + 1, y + 1);
                for (int part = 0; part < 2; ++part) {
                    if (!(valid & (1 << part)))
                        continue;
                    ++tests;
                    Vec normal;
                    double t = part == 0 ? triangle(o, d, a, b, dd, normal)
                                         : triangle(o, d, a, dd, c, normal);
                    int64_t id = (int64_t(y) * (w - 1) + x) * 2 + part;
                    if (std::isfinite(t) && t > near_t && t <= best && t >= node.lo - 1e-8 &&
                        t <= node.hi + 1e-8 && (t < best || chosen < 0 || id < chosen)) {
                        best = t;
                        chosen = id;
                        bestnormal = normal;
                    }
                }
            } else {
                Node children[4];
                int count = 0;
                int level = node.level - 1;
                int size = 1 << level;
                for (int yy = 0; yy < 2; ++yy)
                    for (int xx = 0; xx < 2; ++xx) {
                        int x = node.x * 2 + xx, y = node.y * 2 + yy;
                        if (x >= widths[level] || y >= heights[level])
                            continue;
                        double l = node.lo, r = node.hi;
                        if (clip(au, bu, av, bv, o, d, x * size, y * size,
                                 std::min((x + 1) * size, w - 1), std::min((y + 1) * size, h - 1),
                                 l, r))
                            children[count++] = {level, x, y, l, r};
                    }
                std::sort(children, children + count,
                          [](const Node &a, const Node &b) { return a.lo > b.lo; });
                for (int j = 0; j < count; ++j)
                    stack.push_back(children[j]);
            }
        }
        distances[ray] = chosen < 0 ? INFINITY : best;
        pixel_cells[ray] = chosen;
        double norm = std::sqrt(dot(bestnormal, bestnormal));
        normals[3 * ray] = norm > 0 ? bestnormal.x / norm : 0;
        normals[3 * ray + 1] = norm > 0 ? bestnormal.y / norm : 0;
        normals[3 * ray + 2] = norm > 0 ? bestnormal.z / norm : 0;
        counters[4 * ray] = visits;
        counters[4 * ray + 1] = skips;
        counters[4 * ray + 2] = leaves;
        counters[4 * ray + 3] = tests;
    }
}
