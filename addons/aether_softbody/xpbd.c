/* Gauss-Seidel XPBD kernel: tet-edge struts + tet volume, with per-constraint lambdas. */
#include <math.h>
#include <stdlib.h>

/* gm = tau / dt: XPBD constraint damping (Kelvin-Voigt viscosity, retardation time tau) */
static void strut(double *x, const double *xp, const double *w, int i, int j, double L0, double a, double gm,
                  double *lam) {
    double *p = x + 3 * i, *q = x + 3 * j;
    const double *pp = xp + 3 * i, *qp = xp + 3 * j;
    double d0 = q[0] - p[0], d1 = q[1] - p[1], d2 = q[2] - p[2];
    double L = sqrt(d0 * d0 + d1 * d1 + d2 * d2);
    double wi = w[i], wj = w[j], ws = wi + wj;
    if (L < 1e-12 || ws <= 0.0) return;
    double C = L - L0;
    double gv = ((q[0] - qp[0] - p[0] + pp[0]) * d0 + (q[1] - qp[1] - p[1] + pp[1]) * d1 +
                 (q[2] - qp[2] - p[2] + pp[2]) * d2) / L;
    double dl = (-C - a * *lam - gm * gv) / ((1.0 + gm) * ws + a);
    *lam += dl;
    double s = dl / L;
    d0 *= s; d1 *= s; d2 *= s;
    p[0] -= wi * d0; p[1] -= wi * d1; p[2] -= wi * d2;
    q[0] += wj * d0; q[1] += wj * d1; q[2] += wj * d2;
}

/* densification: struts never collapse below cmin * L0 (hard, keeps tets from inverting) */
static void floor_strut(double *x, const double *w, int i, int j, double Lmin) {
    double *p = x + 3 * i, *q = x + 3 * j;
    double d0 = q[0] - p[0], d1 = q[1] - p[1], d2 = q[2] - p[2];
    double L = sqrt(d0 * d0 + d1 * d1 + d2 * d2);
    double wi = w[i], wj = w[j], ws = wi + wj;
    if (L >= Lmin || L < 1e-12 || ws <= 0.0) return;
    double s = (Lmin - L) / (L * ws);
    d0 *= s; d1 *= s; d2 *= s;
    p[0] -= wi * d0; p[1] -= wi * d1; p[2] -= wi * d2;
    q[0] += wj * d0; q[1] += wj * d1; q[2] += wj * d2;
}

static void volume(double *x, const double *xp, const double *w, const int *t, double V0, double a, double gm,
                   double *lam) {
    double *p0 = x + 3 * t[0], *p1 = x + 3 * t[1], *p2 = x + 3 * t[2], *p3 = x + 3 * t[3];
    double a0 = p1[0] - p0[0], a1 = p1[1] - p0[1], a2 = p1[2] - p0[2];
    double b0 = p2[0] - p0[0], b1 = p2[1] - p0[1], b2 = p2[2] - p0[2];
    double c0 = p3[0] - p0[0], c1 = p3[1] - p0[1], c2 = p3[2] - p0[2];
    double g1[3] = {(b1 * c2 - b2 * c1) / 6.0, (b2 * c0 - b0 * c2) / 6.0, (b0 * c1 - b1 * c0) / 6.0};
    double g2[3] = {(c1 * a2 - c2 * a1) / 6.0, (c2 * a0 - c0 * a2) / 6.0, (c0 * a1 - c1 * a0) / 6.0};
    double g3[3] = {(a1 * b2 - a2 * b1) / 6.0, (a2 * b0 - a0 * b2) / 6.0, (a0 * b1 - a1 * b0) / 6.0};
    double g0[3] = {-(g1[0] + g2[0] + g3[0]), -(g1[1] + g2[1] + g3[1]), -(g1[2] + g2[2] + g3[2])};
    double V = a0 * g1[0] + a1 * g1[1] + a2 * g1[2];
    double w0 = w[t[0]], w1 = w[t[1]], w2 = w[t[2]], w3 = w[t[3]];
    double den = w0 * (g0[0] * g0[0] + g0[1] * g0[1] + g0[2] * g0[2]) +
                 w1 * (g1[0] * g1[0] + g1[1] * g1[1] + g1[2] * g1[2]) +
                 w2 * (g2[0] * g2[0] + g2[1] * g2[1] + g2[2] * g2[2]) +
                 w3 * (g3[0] * g3[0] + g3[1] * g3[1] + g3[2] * g3[2]);
    if (den < 1e-30) return;
    double gv = 0.0;
    const double *G[4] = {g0, g1, g2, g3};
    for (int v = 0; v < 4; v++)
        for (int k = 0; k < 3; k++) gv += G[v][k] * (x[3 * t[v] + k] - xp[3 * t[v] + k]);
    double dl = (-(V - V0) - a * *lam - gm * gv) / ((1.0 + gm) * den + a);
    *lam += dl;
    for (int k = 0; k < 3; k++) {
        p0[k] += w0 * dl * g0[k];
        p1[k] += w1 * dl * g1[k];
        p2[k] += w2 * dl * g2[k];
        p3[k] += w3 * dl * g3[k];
    }
}

/* Spatial hash broad phase over surface samples. Keeps (i<j) with |Pi-Pj| < reach, dropping
   same-body pairs unless self collision is on and their rest distance exceeds excl[body]. */
static long long cellkey(long long x, long long y, long long z) {
    return (x * 73856093LL) ^ (y * 19349663LL) ^ (z * 83492791LL);
}

int pairs(int n, const double *P, const int *body, const double *rest, const double *excl, int selfc,
          double reach, int *head, int nhash, int *next, int *out, int cap) {
    for (int k = 0; k < nhash; k++) head[k] = -1;
    double inv = 1.0 / reach;
    for (int i = 0; i < n; i++) {
        long long h = cellkey((long long)floor(P[3 * i] * inv), (long long)floor(P[3 * i + 1] * inv),
                              (long long)floor(P[3 * i + 2] * inv));
        int b = (int)(((unsigned long long)h) % (unsigned long long)nhash);
        next[i] = head[b];
        head[b] = i;
    }
    int m = 0;
    double r2 = reach * reach;
    for (int i = 0; i < n; i++) {
        long long cx = (long long)floor(P[3 * i] * inv), cy = (long long)floor(P[3 * i + 1] * inv),
                  cz = (long long)floor(P[3 * i + 2] * inv);
        int seen[27], ns = 0;
        for (int dx = -1; dx <= 1; dx++)
            for (int dy = -1; dy <= 1; dy++)
                for (int dz = -1; dz <= 1; dz++) {
                    long long h = cellkey(cx + dx, cy + dy, cz + dz);
                    int b = (int)(((unsigned long long)h) % (unsigned long long)nhash), dup = 0;
                    for (int s = 0; s < ns; s++) dup |= seen[s] == b;
                    if (dup) continue;
                    seen[ns++] = b;
                    for (int j = head[b]; j >= 0; j = next[j]) {
                        if (j <= i) continue;
                        double d0 = P[3 * j] - P[3 * i], d1 = P[3 * j + 1] - P[3 * i + 1],
                               d2 = P[3 * j + 2] - P[3 * i + 2];
                        if (d0 * d0 + d1 * d1 + d2 * d2 >= r2) continue;
                        if (body[i] == body[j]) {
                            if (!selfc) continue;
                            double e0 = rest[3 * j] - rest[3 * i], e1 = rest[3 * j + 1] - rest[3 * i + 1],
                                   e2 = rest[3 * j + 2] - rest[3 * i + 2];
                            double ex = excl[body[i]];
                            if (e0 * e0 + e1 * e1 + e2 * e2 < ex * ex) continue;
                        }
                        if (m < cap) { out[2 * m] = i; out[2 * m + 1] = j; }
                        m++;
                    }
                }
    }
    return m;
}

/* ---------------------------------------------------------------- body-body contact
   Each body carries a signed distance field of its REST shape. A surface sample of another body
   found inside a deformed tet is mapped to rest space (barycentric), the SDF gives depth and the
   rest normal, and F^-T turns that normal into world space. One XPBD contact per sample. */

static int inv3(const double *m, double *o) {
    double a = m[0], b = m[1], c = m[2], d = m[3], e = m[4], f = m[5], g = m[6], h = m[7], i = m[8];
    double A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
    double det = a * A + b * B + c * C;
    if (fabs(det) < 1e-30) return 0;
    double r = 1.0 / det;
    o[0] = A * r; o[1] = -(b * i - c * h) * r; o[2] = (b * f - c * e) * r;
    o[3] = B * r; o[4] = (a * i - c * g) * r; o[5] = -(a * f - c * d) * r;
    o[6] = C * r; o[7] = -(a * h - b * g) * r; o[8] = (a * e - b * d) * r;
    return 1;
}

static int sdf_sample(const double *sdf, const int *dim, const double *lo, double cell, const double *p,
                      double *d, double *g) {
    double u[3];
    int i0[3];
    double f[3];
    for (int k = 0; k < 3; k++) {
        u[k] = (p[k] - lo[k]) / cell;
        if (u[k] < 0.0 || u[k] > dim[k] - 1.001) return 0;
        i0[k] = (int)floor(u[k]);
        f[k] = u[k] - i0[k];
    }
    double c[8];
    for (int n = 0; n < 8; n++) {
        int ix = i0[0] + (n & 1), iy = i0[1] + ((n >> 1) & 1), iz = i0[2] + ((n >> 2) & 1);
        c[n] = sdf[(ix * dim[1] + iy) * dim[2] + iz];
    }
    double fx = f[0], fy = f[1], fz = f[2];
    double c00 = c[0] * (1 - fx) + c[1] * fx, c10 = c[2] * (1 - fx) + c[3] * fx;
    double c01 = c[4] * (1 - fx) + c[5] * fx, c11 = c[6] * (1 - fx) + c[7] * fx;
    double c0 = c00 * (1 - fy) + c10 * fy, c1 = c01 * (1 - fy) + c11 * fy;
    *d = c0 * (1 - fz) + c1 * fz;
    double dx0 = (c[1] - c[0]) * (1 - fy) + (c[3] - c[2]) * fy, dx1 = (c[5] - c[4]) * (1 - fy) + (c[7] - c[6]) * fy;
    double dy0 = c10 - c00, dy1 = c11 - c01;
    g[0] = (dx0 * (1 - fz) + dx1 * fz) / cell;
    g[1] = (dy0 * (1 - fz) + dy1 * fz) / cell;
    g[2] = (c1 - c0) / cell;
    return 1;
}

/* batch SDF lookup for collider contacts: trilinear distance (1e9 outside the grid) and trilinear
   interpolation of the precomputed gradient field grad (dim0*dim1*dim2*3) */
void sdf_query(int n, const double *P, const double *sdf, const double *grad, const int *dim, const double *lo,
               double cell, double *d, double *g) {
    long s1 = dim[2], s0 = (long)dim[1] * dim[2];
    for (int i = 0; i < n; i++) {
        int i0[3], inside = 1;
        double f[3];
        for (int k = 0; k < 3; k++) {
            double u = (P[3 * i + k] - lo[k]) / cell, hi = dim[k] - 1.001;
            if (u < 0.0 || u > hi) inside = 0;
            u = u < 0.0 ? 0.0 : (u > hi ? hi : u);
            i0[k] = (int)floor(u);
            f[k] = u - i0[k];
        }
        double dd = 0.0, g0 = 0.0, g1 = 0.0, g2 = 0.0;
        for (int c = 0; c < 8; c++) {
            int ax = c >> 2 & 1, ay = c >> 1 & 1, az = c & 1;
            double wt = (ax ? f[0] : 1 - f[0]) * (ay ? f[1] : 1 - f[1]) * (az ? f[2] : 1 - f[2]);
            long idx = (i0[0] + ax) * s0 + (i0[1] + ay) * s1 + (i0[2] + az);
            dd += wt * sdf[idx];
            g0 += wt * grad[3 * idx]; g1 += wt * grad[3 * idx + 1]; g2 += wt * grad[3 * idx + 2];
        }
        d[i] = inside ? dd : 1e9;
        g[3 * i] = g0; g[3 * i + 1] = g1; g[3 * i + 2] = g2;
    }
}

static long long ckey(int x, int y, int z) { return cellkey(x, y, z); }

static int *g_head = 0, *g_etet = 0, *g_enext = 0, g_nh = 0, g_cap = 0;
static double *g_bb = 0, g_baabb[6 * 256];
static int g_T = 0;

int body_collide(int N, double *x, const double *xp, const double *X0, const double *w,
                 int T, const int *tets, const int *tet_body,
                 int S, const int *sv, const double *sw, const int *sbody, const double *smu,
                 const int *goff, const int *gdim, const double *glo, const double *gcell, const double *sdf,
                 double thick, double cell, double maxpush, int nbody, int rebuild) {
    double inv = 1.0 / cell;
    if (nbody > 256) nbody = 256;
    if (rebuild || g_T != T) {
        int nh = 2 * T + 64;
        if (nh > g_nh) { g_head = (int *)realloc(g_head, sizeof(int) * nh); g_nh = nh; }
        if (T > g_T || !g_bb) g_bb = (double *)realloc(g_bb, sizeof(double) * 6 * T);
        g_T = T;
        if (!g_cap) { g_cap = 8 * T + 64; g_etet = (int *)malloc(sizeof(int) * g_cap); g_enext = (int *)malloc(sizeof(int) * g_cap); }
        for (int k = 0; k < g_nh; k++) g_head[k] = -1;
        for (int b = 0; b < nbody; b++)
            for (int k = 0; k < 3; k++) { g_baabb[6 * b + k] = 1e30; g_baabb[6 * b + 3 + k] = -1e30; }
        int ne = 0;
        double pad = thick + 0.25 * cell;
        for (int t = 0; t < T; t++) {
            double *B = g_bb + 6 * t;
            for (int k = 0; k < 3; k++) { B[k] = 1e30; B[3 + k] = -1e30; }
            for (int v = 0; v < 4; v++) {
                const double *p = x + 3 * tets[4 * t + v];
                for (int k = 0; k < 3; k++) {
                    if (p[k] < B[k]) B[k] = p[k];
                    if (p[k] > B[3 + k]) B[3 + k] = p[k];
                }
            }
            double *A = g_baabb + 6 * tet_body[t];
            for (int k = 0; k < 3; k++) {
                B[k] -= pad; B[3 + k] += pad;
                if (B[k] < A[k]) A[k] = B[k];
                if (B[3 + k] > A[3 + k]) A[3 + k] = B[3 + k];
            }
            int lo[3], hi[3];
            for (int k = 0; k < 3; k++) { lo[k] = (int)floor(B[k] * inv); hi[k] = (int)floor(B[3 + k] * inv); }
            for (int a = lo[0]; a <= hi[0]; a++)
                for (int b = lo[1]; b <= hi[1]; b++)
                    for (int c = lo[2]; c <= hi[2]; c++) {
                        if (ne >= g_cap) {
                            g_cap *= 2;
                            g_etet = (int *)realloc(g_etet, sizeof(int) * g_cap);
                            g_enext = (int *)realloc(g_enext, sizeof(int) * g_cap);
                        }
                        int h = (int)(((unsigned long long)ckey(a, b, c)) % (unsigned long long)g_nh);
                        g_etet[ne] = t; g_enext[ne] = g_head[h]; g_head[h] = ne; ne++;
                    }
        }
    }
    int nh = g_nh, *head = g_head, *etet = g_etet, *enext = g_enext;
    double *bb = g_bb;
    int hits = 0;
    for (int s = 0; s < S; s++) {
        const int *v = sv + 4 * s;
        const double *a = sw + 4 * s;
        double p[3] = {0, 0, 0}, pp[3] = {0, 0, 0};
        for (int k = 0; k < 4; k++)
            for (int j = 0; j < 3; j++) p[j] += a[k] * x[3 * v[k] + j];
        int near = 0;
        for (int b = 0; b < nbody && !near; b++) {
            const double *A = g_baabb + 6 * b;
            near = b != sbody[s] && p[0] >= A[0] && p[1] >= A[1] && p[2] >= A[2] && p[0] <= A[3] && p[1] <= A[4] &&
                   p[2] <= A[5];
        }
        if (!near) continue;
        for (int k = 0; k < 4; k++)
            for (int j = 0; j < 3; j++) pp[j] += a[k] * xp[3 * v[k] + j];
        int h = (int)(((unsigned long long)ckey((int)floor(p[0] * inv), (int)floor(p[1] * inv),
                                                 (int)floor(p[2] * inv))) % (unsigned long long)nh);
        for (int e = head[h]; e >= 0; e = enext[e]) {
            int t = etet[e], bod = tet_body[t];
            if (bod == sbody[s]) continue;
            const double *B = bb + 6 * t;
            if (p[0] < B[0] || p[1] < B[1] || p[2] < B[2] || p[0] > B[3] || p[1] > B[4] || p[2] > B[5]) continue;
            const int *q = tets + 4 * t;
            const double *x0 = x + 3 * q[0];
            double Ds[9], Di[9];
            for (int r = 0; r < 3; r++)
                for (int c = 0; c < 3; c++) Ds[3 * r + c] = x[3 * q[c + 1] + r] - x0[r];
            if (!inv3(Ds, Di)) continue;
            double rel[3] = {p[0] - x0[0], p[1] - x0[1], p[2] - x0[2]}, b[4];
            for (int r = 0; r < 3; r++) b[r + 1] = Di[3 * r] * rel[0] + Di[3 * r + 1] * rel[1] + Di[3 * r + 2] * rel[2];
            b[0] = 1.0 - b[1] - b[2] - b[3];
            double tol = thick / cell;
            if (b[0] < -tol || b[1] < -tol || b[2] < -tol || b[3] < -tol) continue;
            double X[3] = {0, 0, 0};
            for (int k = 0; k < 4; k++)
                for (int j = 0; j < 3; j++) X[j] += b[k] * X0[3 * q[k] + j];
            double d, g[3];
            if (!sdf_sample(sdf + goff[bod], gdim + 3 * bod, glo + 3 * bod, gcell[bod], X, &d, g)) continue;
            if (d >= thick) continue;
            /* world normal = Ds^-T Dm^T n_rest */
            const double *R0 = X0 + 3 * q[0];
            double Dm[9];
            for (int r = 0; r < 3; r++)
                for (int c = 0; c < 3; c++) Dm[3 * r + c] = X0[3 * q[c + 1] + r] - R0[r];
            double m1[3], n[3];
            for (int c = 0; c < 3; c++) m1[c] = Dm[c] * g[0] + Dm[3 + c] * g[1] + Dm[6 + c] * g[2];
            for (int r = 0; r < 3; r++) n[r] = Di[r] * m1[0] + Di[3 + r] * m1[1] + Di[6 + r] * m1[2];
            double nl = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
            if (nl < 1e-12) continue;
            n[0] /= nl; n[1] /= nl; n[2] /= nl;
            double depth = thick - d;
            /* penetration that already existed at the substep start only bleeds out at maxpush */
            double Pp[9], Pi[9], d0 = thick;
            for (int r = 0; r < 3; r++)
                for (int c = 0; c < 3; c++) Pp[3 * r + c] = xp[3 * q[c + 1] + r] - xp[3 * q[0] + r];
            if (inv3(Pp, Pi)) {
                double rp[3] = {pp[0] - xp[3 * q[0]], pp[1] - xp[3 * q[0] + 1], pp[2] - xp[3 * q[0] + 2]}, c4[4];
                for (int r = 0; r < 3; r++) c4[r + 1] = Pi[3 * r] * rp[0] + Pi[3 * r + 1] * rp[1] + Pi[3 * r + 2] * rp[2];
                c4[0] = 1.0 - c4[1] - c4[2] - c4[3];
                double Xp[3] = {0, 0, 0}, gp[3];
                for (int k = 0; k < 4; k++)
                    for (int j = 0; j < 3; j++) Xp[j] += c4[k] * X0[3 * q[k] + j];
                if (!sdf_sample(sdf + goff[bod], gdim + 3 * bod, glo + 3 * bod, gcell[bod], Xp, &d0, gp)) d0 = thick;
            }
            double old = thick - d0 - maxpush;
            if (old > 0.0) depth -= old;
            if (depth <= 0.0) { hits++; break; }
            double den = 0.0;
            for (int k = 0; k < 4; k++) den += a[k] * a[k] * w[v[k]] + b[k] * b[k] * w[q[k]];
            if (den < 1e-20) continue;
            /* friction from relative tangential travel since the substep start */
            double qq[3] = {0, 0, 0}, qp[3] = {0, 0, 0};
            for (int k = 0; k < 4; k++)
                for (int j = 0; j < 3; j++) { qq[j] += b[k] * x[3 * q[k] + j]; qp[j] += b[k] * xp[3 * q[k] + j]; }
            double dp[3], dn = 0.0;
            for (int j = 0; j < 3; j++) { dp[j] = (p[j] - pp[j]) - (qq[j] - qp[j]); dn += dp[j] * n[j]; }
            double dt3[3], lt = 0.0;
            for (int j = 0; j < 3; j++) { dt3[j] = dp[j] - dn * n[j]; lt += dt3[j] * dt3[j]; }
            lt = sqrt(lt);
            double mu = smu[s], fr = 0.0;
            if (lt > 1e-12) fr = (lt < mu * depth) ? 1.0 : (0.8 * mu * depth / lt);
            double corr[3];
            for (int j = 0; j < 3; j++) corr[j] = (depth * n[j] - fr * dt3[j]) / den;
            for (int k = 0; k < 4; k++) {
                double sa = w[v[k]] * a[k], sb = w[q[k]] * b[k];
                for (int j = 0; j < 3; j++) {
                    x[3 * v[k] + j] += sa * corr[j];
                    x[3 * q[k] + j] -= sb * corr[j];
                }
            }
            hits++;
            break;
        }
    }
    return hits;
}

/* Ground plane z = fz for embedded surface samples, Coulomb friction from travel since substep start. */
void floor_collide(int S, const int *sv, const double *sw, const double *smu, double *x, const double *xp,
                   const double *w, double fz, double thick) {
    for (int s = 0; s < S; s++) {
        const int *v = sv + 4 * s;
        const double *a = sw + 4 * s;
        double pz = 0.0;
        for (int k = 0; k < 4; k++) pz += a[k] * x[3 * v[k] + 2];
        double depth = fz + thick - pz;
        if (depth <= 0.0) continue;
        double den = 0.0, dx = 0.0, dy = 0.0;
        for (int k = 0; k < 4; k++) {
            den += a[k] * a[k] * w[v[k]];
            dx += a[k] * (x[3 * v[k]] - xp[3 * v[k]]);
            dy += a[k] * (x[3 * v[k] + 1] - xp[3 * v[k] + 1]);
        }
        if (den < 1e-20) continue;
        double lt = sqrt(dx * dx + dy * dy), lim = smu[s] * depth, f = 0.0;
        if (lt > 1e-12) f = lt < lim ? 1.0 : 0.8 * lim / lt;
        double cx = -f * dx / den, cy = -f * dy / den, cz = depth / den;
        for (int k = 0; k < 4; k++) {
            double s_ = a[k] * w[v[k]];
            x[3 * v[k]] += s_ * cx;
            x[3 * v[k] + 1] += s_ * cy;
            x[3 * v[k] + 2] += s_ * cz;
        }
    }
}

/* alpha arrays are already divided by dt^2 */
void solve(int iters, double *x, const double *xp, const double *w,
           int ne, const int *e, const double *L0, const double *ae, const double *ge, double *le,
           int nt, const int *t, const double *V0, const double *av, const double *gt, double *lv, int first,
           double cmin) {
    if (first) {
        for (int k = 0; k < ne; k++) le[k] = 0.0;
        for (int k = 0; k < nt; k++) lv[k] = 0.0;
    }
    for (int it = 0; it < iters; it++) {
        if ((it + first) & 1) {
            for (int k = ne - 1; k >= 0; k--) strut(x, xp, w, e[2 * k], e[2 * k + 1], L0[k], ae[k], ge[k], le + k);
            for (int k = nt - 1; k >= 0; k--) volume(x, xp, w, t + 4 * k, V0[k], av[k], gt[k], lv + k);
        } else {
            for (int k = 0; k < ne; k++) strut(x, xp, w, e[2 * k], e[2 * k + 1], L0[k], ae[k], ge[k], le + k);
            for (int k = 0; k < nt; k++) volume(x, xp, w, t + 4 * k, V0[k], av[k], gt[k], lv + k);
        }
    }
    if (cmin > 0.0)
        for (int k = 0; k < ne; k++) floor_strut(x, w, e[2 * k], e[2 * k + 1], cmin * L0[k]);
}
