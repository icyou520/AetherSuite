/* XPBD cloth kernel: distance (stretch/shear) and bending constraints, aerodynamics, SDF colliders,
 * ground, self-collision via spatial hash, edge strain for tearing and blade cuts. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* aero + gravity + damping, then predict: xp = x, x += v dt (w == 0 particles are kinematic) */
void predict(int n, float *x, float *xp, float *v, const float *w, double gx, double gy, double gz, double dt,
             double damp) {
    double f = exp(-damp * dt);
    for (int i = 0; i < n; i++) {
        float *p = x + 3 * i, *q = xp + 3 * i, *u = v + 3 * i;
        q[0] = p[0]; q[1] = p[1]; q[2] = p[2];
        if (w[i] <= 0) continue;
        u[0] = (float)((u[0] + gx * dt) * f);
        u[1] = (float)((u[1] + gy * dt) * f);
        u[2] = (float)((u[2] + gz * dt) * f);
        p[0] += (float)(u[0] * dt); p[1] += (float)(u[1] * dt); p[2] += (float)(u[2] * dt);
    }
}

static double hnoise(double t, double s) {
    return 0.5 * sin(t * 1.7 + s) + 0.3 * sin(t * 3.1 + 2.0 * s) + 0.2 * sin(t * 5.3 + 3.7 * s);
}

/* per-triangle air drag/lift against the (gusting) wind; k = [wx,wy,wz, drag, lift, gust, freq, time] */
void aero(int nt, const int *tri, const float *x, float *v, const float *w, const double *k, double dt) {
    double drag = k[3], lift = k[4], gust = k[5], freq = k[6], t = k[7];
    for (int f = 0; f < nt; f++) {
        int a = tri[3 * f], b = tri[3 * f + 1], c = tri[3 * f + 2];
        const float *pa = x + 3 * a, *pb = x + 3 * b, *pc = x + 3 * c;
        double e1[3] = {pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]};
        double e2[3] = {pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]};
        double nrm[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
        double nl = sqrt(nrm[0] * nrm[0] + nrm[1] * nrm[1] + nrm[2] * nrm[2]);
        if (nl < 1e-12) continue;
        double area = 0.5 * nl;
        nrm[0] /= nl; nrm[1] /= nl; nrm[2] /= nl;
        double cx = (pa[0] + pb[0] + pc[0]) / 3.0, cy = (pa[1] + pb[1] + pc[1]) / 3.0, cz = (pa[2] + pb[2] + pc[2]) / 3.0;
        double g = 1.0 + gust * hnoise(t * freq + 0.37 * cx + 0.21 * cy, 0.13 * cz);
        double wind[3] = {k[0] * g, k[1] * g, k[2] * g};
        double vr[3];
        for (int d = 0; d < 3; d++) vr[d] = (v[3 * a + d] + v[3 * b + d] + v[3 * c + d]) / 3.0 - wind[d];
        double vn = vr[0] * nrm[0] + vr[1] * nrm[1] + vr[2] * nrm[2];
        double vl = sqrt(vr[0] * vr[0] + vr[1] * vr[1] + vr[2] * vr[2]);
        /* quadratic drag along the normal (drag = 0.5 rho Cd), lift across the flow */
        double fn = drag * area * vn * fabs(vn);
        double tl[3] = {0, 0, 0};
        double fl = 0.0;
        if (lift > 0 && vl > 1e-6) {
            for (int d = 0; d < 3; d++) tl[d] = nrm[d] - vn / (vl * vl) * vr[d];
            double tn = sqrt(tl[0] * tl[0] + tl[1] * tl[1] + tl[2] * tl[2]);
            if (tn > 1e-9) {
                for (int d = 0; d < 3; d++) tl[d] /= tn;
                fl = -lift * area * vn * fabs(vn);
            }
        }
        int id[3] = {a, b, c};
        for (int j = 0; j < 3; j++) {
            double wi = w[id[j]];
            if (wi <= 0) continue;
            double dvn = fn * wi / 3.0 * dt, dvl = fl * wi / 3.0 * dt;
            double cap = 0.9 * fabs(vn);
            if (dvn > cap) dvn = cap; else if (dvn < -cap) dvn = -cap;
            if (dvl > cap) dvl = cap; else if (dvl < -cap) dvl = -cap;
            for (int d = 0; d < 3; d++) v[3 * id[j] + d] += (float)(-dvn * nrm[d] + dvl * tl[d]);
        }
    }
}

/* Gauss-Seidel XPBD distance constraints; alpha = compliance / dt^2; lam accumulates per constraint.
 * comp may be per-constraint (stride 1) or a single value (cstride 0). */
void distance(int nc, const int *idx, const float *L0, const float *comp, int cstride, float *x, const float *w,
              double dt, float *lam, double compress) {
    double idt2 = 1.0 / (dt * dt);
    for (int c = 0; c < nc; c++) {
        int i = idx[2 * c], j = idx[2 * c + 1];
        double wi = w[i], wj = w[j], ws = wi + wj;
        if (ws <= 0) continue;
        float *p = x + 3 * i, *q = x + 3 * j;
        double d0 = q[0] - p[0], d1 = q[1] - p[1], d2 = q[2] - p[2];
        double L = sqrt(d0 * d0 + d1 * d1 + d2 * d2);
        if (L < 1e-12) continue;
        double C = L - L0[c];
        double a = comp[c * cstride] * idt2;
        if (C < 0) a *= compress; /* softer in compression so cloth buckles instead of resisting */
        double dl = (-C - a * lam[c]) / (ws + a);
        lam[c] += (float)dl;
        double s = dl / L;
        d0 *= s; d1 *= s; d2 *= s;
        p[0] -= (float)(wi * d0); p[1] -= (float)(wi * d1); p[2] -= (float)(wi * d2);
        q[0] += (float)(wj * d0); q[1] += (float)(wj * d1); q[2] += (float)(wj * d2);
    }
}

void velocities(int n, const float *x, const float *xp, float *v, const float *w, double dt, double maxv) {
    double id = 1.0 / dt;
    for (int i = 0; i < n; i++) {
        double a = (x[3 * i] - xp[3 * i]) * id, b = (x[3 * i + 1] - xp[3 * i + 1]) * id,
               c = (x[3 * i + 2] - xp[3 * i + 2]) * id;
        double s = sqrt(a * a + b * b + c * c);
        if (s > maxv) { a *= maxv / s; b *= maxv / s; c *= maxv / s; }
        v[3 * i] = (float)a; v[3 * i + 1] = (float)b; v[3 * i + 2] = (float)c;
    }
}

void ground(int n, float *x, const float *xp, const float *w, double h, double thick, double friction) {
    for (int i = 0; i < n; i++) {
        if (w[i] <= 0) continue;
        float *p = x + 3 * i;
        double pen = h + thick - p[2];
        if (pen <= 0) continue;
        p[2] = (float)(h + thick);
        /* static/kinetic friction on the tangential displacement of this substep */
        double dx = p[0] - xp[3 * i], dy = p[1] - xp[3 * i + 1];
        double dt = sqrt(dx * dx + dy * dy);
        if (dt < 1e-12) continue;
        double s = fmin(1.0, friction * pen * 4.0 / dt + friction * 0.5);
        p[0] -= (float)(dx * s); p[1] -= (float)(dy * s);
    }
}

static double samp(const float *g, int sx, int sy, int sz, double fx, double fy, double fz) {
    if (fx < 0) fx = 0; if (fy < 0) fy = 0; if (fz < 0) fz = 0;
    if (fx > sx - 1.001) fx = sx - 1.001; if (fy > sy - 1.001) fy = sy - 1.001; if (fz > sz - 1.001) fz = sz - 1.001;
    int i = (int)fx, j = (int)fy, k = (int)fz;
    double u = fx - i, v = fy - j, t = fz - k;
    const float *c = g + ((size_t)k * sy + j) * sx + i;
    size_t X = 1, Y = sx, Z = (size_t)sx * sy;
    double a = c[0] * (1 - u) + c[X] * u, b = c[Y] * (1 - u) + c[Y + X] * u;
    double d = c[Z] * (1 - u) + c[Z + X] * u, e = c[Z + Y] * (1 - u) + c[Z + Y + X] * u;
    return (a * (1 - v) + b * v) * (1 - t) + (d * (1 - v) + e * v) * t;
}

static inline void xform(const double *M, double x, double y, double z, double *o) {
    o[0] = M[0] * x + M[1] * y + M[2] * z + M[3];
    o[1] = M[4] * x + M[5] * y + M[6] * z + M[7];
    o[2] = M[8] * x + M[9] * y + M[10] * z + M[11];
}

/* push particles out of a moving SDF collider (thickness `thick`), with friction relative to its surface motion */
int collide_sdf(int n, float *x, const float *xp, const float *w, uint8_t *hit, const float *sdf, int sx, int sy,
                int sz, double h, double ox, double oy, double oz, const double *Minv, const double *M,
                const double *Mprev, double scale, double thick, double friction) {
    int hits = 0;
    for (int p = 0; p < n; p++) {
        if (w[p] <= 0) continue;
        double l[3];
        xform(Minv, x[3 * p], x[3 * p + 1], x[3 * p + 2], l);
        double fx = (l[0] - ox) / h, fy = (l[1] - oy) / h, fz = (l[2] - oz) / h;
        if (fx < 0 || fy < 0 || fz < 0 || fx > sx - 1 || fy > sy - 1 || fz > sz - 1) continue;
        double phi = samp(sdf, sx, sy, sz, fx, fy, fz) * scale - thick;
        if (phi >= 0) continue;
        double gx = samp(sdf, sx, sy, sz, fx + 0.5, fy, fz) - samp(sdf, sx, sy, sz, fx - 0.5, fy, fz);
        double gy = samp(sdf, sx, sy, sz, fx, fy + 0.5, fz) - samp(sdf, sx, sy, sz, fx, fy - 0.5, fz);
        double gz = samp(sdf, sx, sy, sz, fx, fy, fz + 0.5) - samp(sdf, sx, sy, sz, fx, fy, fz - 0.5);
        double nx = Minv[0] * gx + Minv[4] * gy + Minv[8] * gz;
        double ny = Minv[1] * gx + Minv[5] * gy + Minv[9] * gz;
        double nz = Minv[2] * gx + Minv[6] * gy + Minv[10] * gz;
        double nl = sqrt(nx * nx + ny * ny + nz * nz);
        if (nl < 1e-12) continue;
        nx /= nl; ny /= nl; nz /= nl;
        x[3 * p] -= (float)(nx * phi); x[3 * p + 1] -= (float)(ny * phi); x[3 * p + 2] -= (float)(nz * phi);
        /* collider displacement at this point over the substep */
        double a[3], b[3];
        xform(Mprev, l[0], l[1], l[2], a);
        xform(M, l[0], l[1], l[2], b);
        double rel[3];
        for (int d = 0; d < 3; d++) rel[d] = (x[3 * p + d] - xp[3 * p + d]) - (b[d] - a[d]);
        double rn = rel[0] * nx + rel[1] * ny + rel[2] * nz;
        double tg[3] = {rel[0] - rn * nx, rel[1] - rn * ny, rel[2] - rn * nz};
        double tl = sqrt(tg[0] * tg[0] + tg[1] * tg[1] + tg[2] * tg[2]);
        if (tl > 1e-12) {
            double s = fmin(1.0, friction * (-phi) * 4.0 / tl + friction * 0.5);
            for (int d = 0; d < 3; d++) x[3 * p + d] -= (float)(tg[d] * s);
        }
        if (hit) hit[p] = 1;
        hits++;
    }
    return hits;
}

/* mark edges whose midpoint is inside a blade collider (sdf < thick) */
int cut_edges(int ne, const int *idx, const float *x, uint8_t *cut, const float *sdf, int sx, int sy, int sz, double h,
              double ox, double oy, double oz, const double *Minv, double scale, double thick) {
    int c = 0;
    for (int e = 0; e < ne; e++) {
        int i = idx[2 * e], j = idx[2 * e + 1];
        double m[3] = {0.5 * (x[3 * i] + x[3 * j]), 0.5 * (x[3 * i + 1] + x[3 * j + 1]), 0.5 * (x[3 * i + 2] + x[3 * j + 2])};
        double l[3];
        xform(Minv, m[0], m[1], m[2], l);
        double fx = (l[0] - ox) / h, fy = (l[1] - oy) / h, fz = (l[2] - oz) / h;
        if (fx < 0 || fy < 0 || fz < 0 || fx > sx - 1 || fy > sy - 1 || fz > sz - 1) continue;
        if (samp(sdf, sx, sy, sz, fx, fy, fz) * scale < thick) { cut[e] = 1; c++; }
    }
    return c;
}

/* strain per constraint: L / L0 - 1 */
void strain(int nc, const int *idx, const float *L0, const float *x, float *out) {
    for (int c = 0; c < nc; c++) {
        int i = idx[2 * c], j = idx[2 * c + 1];
        double d0 = x[3 * j] - x[3 * i], d1 = x[3 * j + 1] - x[3 * i + 1], d2 = x[3 * j + 2] - x[3 * i + 2];
        out[c] = (float)(sqrt(d0 * d0 + d1 * d1 + d2 * d2) / fmax(L0[c], 1e-9) - 1.0);
    }
}

/* ------------------------------------------------------------------ self collision */

static inline uint32_t hcell(int a, int b, int c, uint32_t mask) {
    return ((uint32_t)a * 73856093u ^ (uint32_t)b * 19349663u ^ (uint32_t)c * 83492791u) & mask;
}

/* particle-particle repulsion at distance < rad; pairs with the same source vertex (`orig`) or closer than
 * `rest_ok` at rest are skipped via the rest positions X0 of their source vertices. tmp: workspace ints (3n + 2^k) */
void self_collide(int n, float *x, const float *w, const int *orig, const float *X0, double rad, double rest_mul,
                  int *cell_start, int nb, int *order, int *pcell) {
    uint32_t mask = (uint32_t)nb - 1;
    double inv = 1.0 / rad;
    memset(cell_start, 0, sizeof(int) * (nb + 1));
    for (int i = 0; i < n; i++) {
        int a = (int)floor(x[3 * i] * inv), b = (int)floor(x[3 * i + 1] * inv), c = (int)floor(x[3 * i + 2] * inv);
        pcell[i] = (int)hcell(a, b, c, mask);
        cell_start[pcell[i] + 1]++;
    }
    for (int k = 0; k < nb; k++) cell_start[k + 1] += cell_start[k];
    int *fill = (int *)malloc(sizeof(int) * nb);
    memcpy(fill, cell_start, sizeof(int) * nb);
    for (int i = 0; i < n; i++) order[fill[pcell[i]]++] = i;
    free(fill);
    double r2 = rad * rad, rest2 = rest_mul * rest_mul * r2;
    for (int i = 0; i < n; i++) {
        if (w[i] <= 0) continue;
        int a = (int)floor(x[3 * i] * inv), b = (int)floor(x[3 * i + 1] * inv), c = (int)floor(x[3 * i + 2] * inv);
        for (int da = -1; da <= 1; da++)
            for (int db = -1; db <= 1; db++)
                for (int dc = -1; dc <= 1; dc++) {
                    uint32_t h = hcell(a + da, b + db, c + dc, mask);
                    for (int s = cell_start[h]; s < cell_start[h + 1]; s++) {
                        int j = order[s];
                        if (j <= i) continue;
                        double d0 = x[3 * j] - x[3 * i], d1 = x[3 * j + 1] - x[3 * i + 1], d2 = x[3 * j + 2] - x[3 * i + 2];
                        double dd = d0 * d0 + d1 * d1 + d2 * d2;
                        if (dd >= r2 || dd < 1e-16) continue;
                        int oi = orig[i], oj = orig[j];
                        if (oi == oj) continue;
                        double e0 = X0[3 * oj] - X0[3 * oi], e1 = X0[3 * oj + 1] - X0[3 * oi + 1], e2 = X0[3 * oj + 2] - X0[3 * oi + 2];
                        if (e0 * e0 + e1 * e1 + e2 * e2 < rest2) continue;
                        double wi = w[i], wj = w[j], ws = wi + wj;
                        if (ws <= 0) continue;
                        double L = sqrt(dd), s = (rad - L) / (L * ws);
                        d0 *= s; d1 *= s; d2 *= s;
                        x[3 * i] -= (float)(wi * d0); x[3 * i + 1] -= (float)(wi * d1); x[3 * i + 2] -= (float)(wi * d2);
                        x[3 * j] += (float)(wj * d0); x[3 * j + 1] += (float)(wj * d1); x[3 * j + 2] += (float)(wj * d2);
                    }
                }
    }
}
