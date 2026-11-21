/* pdlat.c -- matrix-free lattice solver for TC-BBPD and OSB-PD (LPS) in 2D or 3D, generalising kw3d.c.
   Same models and set-ups as dyn3d.py (and, for d = 2, dyn_tcbbpd.py):

     cases:  0 Kalthoff-Winkler plate (100 x 200 mm, notches at y = +-25 mm, impact 16.5 m/s)
             1 Ha-Bobaru branching plate (100 x 40 mm, pre-crack y = 0, x < 50 mm, sigma on the edge layers)
             2 uniaxial compression with inclined flaws (wing cracks): nx dx x 152.4 mm, zero-width flaws given as
               segments seg<k> = x1,y1,x2,y2; bottom layer (delta thick) fixed in y, top layer moved at -vload in y
               (ramped over tramp), both layers no-fail; one bottom node pinned in x; mass-proportional damping
               damp (1/s); contact: bonds broken during the run (contact 1; open flaws) or also
               the pre-cut flaw bonds (contact 2; closed flaws) carry cc beta g s when s < 0
     models: 0 TC   s = (l-r)/r, S_i = sum w s phi, w = c beta g r V, q_i = Q_i S_i,
                    F = c beta g (s + phi.(q_i + q_j)),
                    Q_i = zeta/(2 N_i) A (plain TC; N_i = (d-1)/d sum w)  or  M_i^-1 (C - M_i/2) M_i^-1 (surf = 1)
             1 OSB  e = l - r, th_i = d/m_i sum om beta r e V, m_i = sum om beta r^2 V,
                    t_i = (d K th_i/m_i) r + (a G/m_i)(e - th_i r/d), a = 8 (2D) / 15 (3D), F = om beta (t_i + t_j)
             profile g = om = 1 (prof 0) or max(0, 1 - (r/delta)^2) (prof 1)
     All node sums include the pre-cut bonds (fixed reference families).  Break when s > s0.
     Damage is measured against the plate before the notches are cut: the reference sums den, denb also
     include the bonds to the removed notch nodes, which count as broken.
     jitter: optional file of node offsets (float64, n x d, kept nodes in grid order); nodes move, the
             connectivity and beta stay those of the regular grid (as dyn_tcbbpd.kalthoff with a seed).

   Every bond is a lattice offset k of node i; one intact bit per (node, offset).  Pull layout: each node
   evaluates its own bonds; both ends compute bit-identical stretches, so breaking stays symmetric.

   Build: gcc -O3 -march=native -ffp-contract=off -fopenmp -DDIM=3 pdlat.c -o pdlat3.exe -lm   (and -DDIM=2)
   Usage: pdlat<d> paramfile          (key value lines, written by pdlat_run.py)
   Output: int64 n, int32 d, int32 nsnap, double snap_t[nsnap], double dt, float X[n][d], float u[n][d],
           float dmg[nsnap][n] (model weights), float dmgb[nsnap][n] (beta weights, bonds with lattice r < delta), int64 broken (bonds with lattice r < delta),
           int32 ntip, double tip[ntip][2] (t, largest x with dmg > 0.35 and |y| < 18 mm; branching)
                                            (t, top-platen reaction per unit thickness in N/m; compression) */
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef DIM
#define DIM 3
#endif
#define D DIM
#define NS (D * (D + 1) / 2)
#define NQ (NS * (NS + 1) / 2)
#define SQ2 1.4142135623730951

/* parameters */
static int pcase, model, prof, surf, check, nsnap, hyb;
static uint8_t *ntype;               /* hyb > 0: 0 TC:S (truncated reference family), 1 BB (q = 0), 2 OSB */
static double m_, dx, c0, zeta, s0, lam, muL, Kb, Gb, rho, dtin, dtfrac, T, notch_eps, sig, snapt[16];
static int contact, nseg;
static double cc, damp, vload, tramp, seg[8][4];
static char jitfile[512] = "-", out[512], ufile[512], afile[512];
static int nx, ny, nz;

static int K, W;
static int64_t N;
static double V, kk, delta;
static int *off;                    /* K x 3 */
static int *half;
static int64_t *dI;
static double *rk, *betak, *gk, *phik;
static uint8_t *keep, *edge;
static uint64_t *mask, *cmask, *emask;  /* cmask: offsets with lattice r < delta (common to all profiles); emask: existing bonds incl. pre-cut (contact) */
static double *jit;                 /* N x D or NULL */
static double *qv, *th, *mnode, *den, *denb, *Qtab, *bforce;
static int32_t *qidx;

static void *xalloc(size_t n) {
    void *p = calloc(1, n ? n : 1);
    if (!p) { fprintf(stderr, "out of memory (%llu bytes)\n", (unsigned long long)n); exit(1); }
    return p;
}

static void read_params(const char *fn) {
    FILE *f = fopen(fn, "r");
    if (!f) { fprintf(stderr, "cannot open %s\n", fn); exit(1); }
    char key[64], val[512];
    while (fscanf(f, "%63s %511s", key, val) == 2) {
#define P_D(name) else if (!strcmp(key, #name)) name = atof(val);
#define P_I(name) else if (!strcmp(key, #name)) name = atoi(val);
#define P_S(name) else if (!strcmp(key, #name)) strcpy(name, val);
        if (!strcmp(key, "case")) pcase = atoi(val);
        else if (!strcmp(key, "m")) m_ = atof(val);
        else if (!strcmp(key, "dx")) dx = atof(val);
        else if (!strcmp(key, "c")) c0 = atof(val);
        else if (!strcmp(key, "lam")) lam = atof(val);
        else if (!strcmp(key, "mu")) muL = atof(val);
        else if (!strcmp(key, "K")) Kb = atof(val);
        else if (!strcmp(key, "G")) Gb = atof(val);
        else if (!strcmp(key, "dt")) dtin = atof(val);
        else if (!strncmp(key, "seg", 3) && key[3]) {
            int k = atoi(key + 3);
            if (k < 0 || k >= 8 || sscanf(val, "%lf,%lf,%lf,%lf", seg[k], seg[k] + 1, seg[k] + 2, seg[k] + 3) != 4) {
                fprintf(stderr, "bad %s\n", key); exit(1); }
            if (k + 1 > nseg) nseg = k + 1;
        }
        else if (!strncmp(key, "snap", 4) && key[4]) { int k = atoi(key + 4); if (k >= 0 && k < 16) snapt[k] = atof(val); }
        P_I(contact) P_D(cc) P_D(damp) P_D(vload) P_D(tramp)
        P_I(model) P_I(prof) P_I(surf) P_I(check) P_I(nsnap) P_I(nx) P_I(ny) P_I(nz) P_I(hyb)
        P_D(zeta) P_D(s0) P_D(rho) P_D(dtfrac) P_D(T) P_D(notch_eps) P_D(sig)
        P_S(jitfile) P_S(out) P_S(ufile) P_S(afile)
        else { fprintf(stderr, "unknown key %s\n", key); exit(1); }
    }
    fclose(f);
}

static inline void grid_idx(int64_t i, int64_t *ix, int64_t *iy, int64_t *iz) {
    *iz = i % nz; *iy = (i / nz) % ny; *ix = i / ((int64_t)ny * nz);
}

static double Ly(void) { return pcase == 0 ? 0.2 : pcase == 1 ? 0.04 : 0.1524; }

static void lattice_x(int64_t i, double *x) {          /* cell-centred regular grid, origin (0, -Ly/2, 0) */
    int64_t ix, iy, iz; grid_idx(i, &ix, &iy, &iz);
    x[0] = (ix + 0.5) * dx; x[1] = -Ly() / 2 + (iy + 0.5) * dx;
    if (D == 3) x[2] = (iz + 0.5) * dx;
}

static void node_x(int64_t i, double *x) {
    lattice_x(i, x);
    if (jit) for (int c = 0; c < D; c++) x[c] += jit[D * i + c];
}

static int sgn(double a) { return (a > 0) - (a < 0); }

static int cut_line(const double *xi, const double *xj, double yc, double xa, double xb) {   /* D2.cut_bonds */
    double yi = xi[1] - yc, yj = xj[1] - yc;
    if (sgn(yi) == sgn(yj)) return 0;
    volatile double t = yi / (yi - yj), p = t * (xj[0] - xi[0]);
    double xc = xi[0] + p;
    return xc >= xa && xc <= xb;
}

static double orient(const double *a, const double *b, const double *c) {
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
}

static int cut_seg(const double *xi, const double *xj, const double *s) {   /* bond crosses segment (x-y plane) */
    double p[2] = {s[0], s[1]}, q[2] = {s[2], s[3]};
    return sgn(orient(p, q, xi)) * sgn(orient(p, q, xj)) < 0 && sgn(orient(xi, xj, p)) * sgn(orient(xi, xj, q)) < 0;
}

static int is_cut(const double *xi, const double *xj) {
    if (pcase == 2) { for (int k = 0; k < nseg; k++) if (cut_seg(xi, xj, seg[k])) return 1; return 0; }
    if (pcase == 0) return cut_line(xi, xj, 0.025, -1.0, 0.05) || cut_line(xi, xj, -0.025, -1.0, 0.05);
    return cut_line(xi, xj, 0.0, -1.0, 0.05);
}

static double gprof(double r) {
    if (!prof) return 1.0;
    double q = r / delta, g = 1 - q * q;
    return g > 0 ? g : 0.0;
}

static void mandel(const double *n, double *ph) {
#if D == 3
    ph[0] = n[0] * n[0]; ph[1] = n[1] * n[1]; ph[2] = n[2] * n[2];
    ph[3] = SQ2 * n[1] * n[2]; ph[4] = SQ2 * n[0] * n[2]; ph[5] = SQ2 * n[0] * n[1];
#else
    ph[0] = n[0] * n[0]; ph[1] = n[1] * n[1]; ph[2] = SQ2 * n[0] * n[1];
#endif
}

static int invn(const double *A, double *B, int n) {   /* Gauss-Jordan, partial pivoting */
    double M[6][12];
    for (int i = 0; i < n; i++) for (int j = 0; j < 2 * n; j++) M[i][j] = j < n ? A[i * n + j] : (j - n == i);
    for (int c = 0; c < n; c++) {
        int p = c;
        for (int r = c + 1; r < n; r++) if (fabs(M[r][c]) > fabs(M[p][c])) p = r;
        if (fabs(M[p][c]) < 1e-300) return 1;
        if (p != c) for (int j = 0; j < 2 * n; j++) { double t = M[p][j]; M[p][j] = M[c][j]; M[c][j] = t; }
        double d = 1.0 / M[c][c];
        for (int j = 0; j < 2 * n; j++) M[c][j] *= d;
        for (int r = 0; r < n; r++)
            if (r != c && M[r][c] != 0.0) { double f = M[r][c]; for (int j = 0; j < 2 * n; j++) M[r][j] -= f * M[c][j]; }
    }
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) B[i * n + j] = M[i][j + n];
    return 0;
}

static void make_Q(const double *M, double Nn, double *Qp) {
    double Q[NS * NS];
    if (surf) {
        double Mi[NS * NS], Tm[NS * NS], C[NS * NS] = {0};
        for (int a = 0; a < D; a++) for (int b = 0; b < D; b++) C[a * NS + b] = lam;
        for (int a = 0; a < NS; a++) C[a * NS + a] += 2 * muL;
        if (invn(M, Mi, NS)) { fprintf(stderr, "singular M\n"); exit(1); }
        for (int a = 0; a < NS * NS; a++) C[a] -= 0.5 * M[a];
        for (int a = 0; a < NS; a++) for (int b = 0; b < NS; b++) {
            double s = 0; for (int k = 0; k < NS; k++) s += C[a * NS + k] * Mi[k * NS + b]; Tm[a * NS + b] = s; }
        for (int a = 0; a < NS; a++) for (int b = 0; b < NS; b++) {
            double s = 0; for (int k = 0; k < NS; k++) s += Mi[a * NS + k] * Tm[k * NS + b]; Q[a * NS + b] = s; }
    } else {
        double f = zeta / (2 * Nn);
        memset(Q, 0, sizeof Q);
        for (int a = 0; a < D; a++) for (int b = 0; b < D; b++) Q[a * NS + b] = (a != b) * f;
        for (int a = D; a < NS; a++) Q[a * NS + a] = -f;
    }
    for (int a = 0, p = 0; a < NS; a++) for (int b = a; b < NS; b++) Qp[p++] = 0.5 * (Q[a * NS + b] + Q[b * NS + a]);
}

static inline void qmul(const double *Qp, const double *S, double *q) {
    double Qf[NS][NS];
    for (int a = 0, p = 0; a < NS; a++) for (int b = a; b < NS; b++) { Qf[a][b] = Qf[b][a] = Qp[p++]; }
    for (int a = 0; a < NS; a++) { double s = 0; for (int b = 0; b < NS; b++) s += Qf[a][b] * S[b]; q[a] = s; }
}

/* reference bond vector, length, direction tensor and weights for (i, k) */
static inline void bond_ref(int64_t i, int k, double *xi0, double *r, double *g, double *ph) {
    for (int c = 0; c < D; c++) xi0[c] = off[3 * k + c] * dx;
    if (jit) {
        int64_t j = i + dI[k];
        for (int c = 0; c < D; c++) xi0[c] += jit[D * j + c] - jit[D * i + c];
        double rr = 0; for (int c = 0; c < D; c++) rr += xi0[c] * xi0[c];
        *r = sqrt(rr); *g = gprof(*r);
        if (ph) { double n[3]; for (int c = 0; c < D; c++) n[c] = xi0[c] / *r; mandel(n, ph); }
    } else {
        *r = rk[k]; *g = gk[k];
        if (ph) memcpy(ph, phik + NS * k, NS * sizeof(double));
    }
}

#define FOR_BONDS(i) \
    for (int w_ = 0; w_ < W; w_++) for (uint64_t bits_ = mask[(i) * W + w_]; bits_; bits_ &= bits_ - 1)

static inline void contact_force(int64_t i, const double *U, double *ac) {   /* broken / pre-cut bonds in compression */
    const double *ui = U + D * i;
    for (int w_ = 0; w_ < W; w_++) for (uint64_t bits_ = emask[i * W + w_] & ~mask[i * W + w_]; bits_; bits_ &= bits_ - 1) {
        int k = w_ * 64 + __builtin_ctzll(bits_);
        const double *uj = U + D * (i + dI[k]);
        double x0[3], r, g, dd[3], l2 = 0;
        bond_ref(i, k, x0, &r, &g, NULL);
        for (int c = 0; c < D; c++) { dd[c] = x0[c] + (uj[c] - ui[c]); l2 += dd[c] * dd[c]; }
        double l = sqrt(l2), s = (l - r) / r;
        if (s < 0) { double F = cc * betak[k] * g * s / l; for (int c = 0; c < D; c++) ac[c] += F * dd[c]; }
    }
}

/* Hybrid (hyb 1: TC:S layer + BB bulk, hyb 2: TC:S layer + OSB bulk).  Each node has one energy; the bond force
   is the sum of its two end contributions:  TC/BB end  c0 beta g (s/2 + phi.q_end)   (q = 0 for BB),
   OSB end  beta g t_end,  t = (D K th/m) r + (a G/m)(e - th r/D),  e = l - r.  Same kk scaling as both models. */
static void accel_hyb(const double *U, double *A, int brk) {
    const double s0b = brk ? s0 : INFINITY, a8 = D == 2 ? 8.0 : 15.0;
#pragma omp parallel for schedule(dynamic, 512)
    for (int64_t i = 0; i < N; i++) {
        if (!keep[i]) continue;
        double S[NS] = {0}, t = 0;
        const int ty = ntype[i];
        const double *ui = U + D * i;
        FOR_BONDS(i) {
            int k = w_ * 64 + __builtin_ctzll(bits_);
            int64_t j = i + dI[k];
            const double *uj = U + D * j;
            double x0[3], r, g, ph[NS], dd[3], l2 = 0;
            bond_ref(i, k, x0, &r, &g, ty == 0 ? ph : NULL);
            for (int c = 0; c < D; c++) { dd[c] = x0[c] + (uj[c] - ui[c]); l2 += dd[c] * dd[c]; }
            double l = sqrt(l2), s = (l - r) / r;
            if (s > s0b && !(edge[i] || edge[j])) { mask[i * W + w_] &= ~(1ull << (k & 63)); continue; }
            if (ty == 0) { double ws = c0 * betak[k] * g * r * V * s; for (int a = 0; a < NS; a++) S[a] += ws * ph[a]; }
            else if (ty == 2) t += betak[k] * g * r * (l - r) * V;
        }
        if (ty == 0) qmul(Qtab + NQ * (int64_t)qidx[i], S, qv + NS * i);
        else for (int a = 0; a < NS; a++) qv[NS * i + a] = 0.0;
        if (ty == 2) th[i] = D / mnode[i] * t;
    }
#pragma omp parallel for schedule(dynamic, 512)
    for (int64_t i = 0; i < N; i++) {
        double ac[3] = {0, 0, 0};
        if (keep[i]) {
            const double *ui = U + D * i, *qi = qv + NS * i;
            const int ti = ntype[i];
            FOR_BONDS(i) {
                int k = w_ * 64 + __builtin_ctzll(bits_);
                int64_t j = i + dI[k];
                const double *uj = U + D * j, *qj = qv + NS * j;
                const int tj = ntype[j];
                double x0[3], r, g, ph[NS], dd[3], l2 = 0;
                bond_ref(i, k, x0, &r, &g, (ti == 0 || tj == 0) ? ph : NULL);
                for (int c = 0; c < D; c++) { dd[c] = x0[c] + (uj[c] - ui[c]); l2 += dd[c] * dd[c]; }
                double l = sqrt(l2), e = l - r, s = e / r, F = 0;
                if (ti == 2) F += (D * Kb * th[i] / mnode[i]) * r + (a8 * Gb / mnode[i]) * (e - th[i] * r / D);
                else { double cp = 0.5 * s; if (ti == 0) for (int a = 0; a < NS; a++) cp += ph[a] * qi[a]; F += c0 * cp; }
                if (tj == 2) F += (D * Kb * th[j] / mnode[j]) * r + (a8 * Gb / mnode[j]) * (e - th[j] * r / D);
                else { double cp = 0.5 * s; if (tj == 0) for (int a = 0; a < NS; a++) cp += ph[a] * qj[a]; F += c0 * cp; }
                F *= betak[k] * g / l;
                for (int c = 0; c < D; c++) ac[c] += F * dd[c];
            }
            if (emask) contact_force(i, U, ac);
        }
        for (int c = 0; c < D; c++) A[D * i + c] = kk * ac[c] + (bforce ? bforce[D * i + c] / rho : 0.0);
    }
}

static void accel(const double *U, double *A, int brk) {
    const double s0b = brk ? s0 : INFINITY;
    if (hyb) { accel_hyb(U, A, brk); return; }
    if (model == 0) {
#pragma omp parallel for schedule(dynamic, 512)
        for (int64_t i = 0; i < N; i++) {
            if (!keep[i]) continue;
            double S[NS] = {0};
            const double *ui = U + D * i;
            FOR_BONDS(i) {
                int k = w_ * 64 + __builtin_ctzll(bits_);
                int64_t j = i + dI[k];
                const double *uj = U + D * j;
                double x0[3], r, g, ph[NS], dd[3], l2 = 0;
                bond_ref(i, k, x0, &r, &g, ph);
                for (int c = 0; c < D; c++) { dd[c] = x0[c] + (uj[c] - ui[c]); l2 += dd[c] * dd[c]; }
                double s = (sqrt(l2) - r) / r;
                if (s > s0b && !(edge[i] || edge[j])) { mask[i * W + w_] &= ~(1ull << (k & 63)); continue; }
                double ws = c0 * betak[k] * g * r * V * s;
                for (int a = 0; a < NS; a++) S[a] += ws * ph[a];
            }
            qmul(Qtab + NQ * (int64_t)qidx[i], S, qv + NS * i);
        }
#pragma omp parallel for schedule(dynamic, 512)
        for (int64_t i = 0; i < N; i++) {
            double ac[3] = {0, 0, 0};
            if (keep[i]) {
                const double *ui = U + D * i, *qi = qv + NS * i;
                FOR_BONDS(i) {
                    int k = w_ * 64 + __builtin_ctzll(bits_);
                    int64_t j = i + dI[k];
                    const double *uj = U + D * j, *qj = qv + NS * j;
                    double x0[3], r, g, ph[NS], dd[3], l2 = 0, cpl = 0;
                    bond_ref(i, k, x0, &r, &g, ph);
                    for (int c = 0; c < D; c++) { dd[c] = x0[c] + (uj[c] - ui[c]); l2 += dd[c] * dd[c]; }
                    double l = sqrt(l2), s = (l - r) / r;
                    for (int a = 0; a < NS; a++) cpl += ph[a] * (qi[a] + qj[a]);
                    double F = c0 * betak[k] * g * (s + cpl) / l;
                    for (int c = 0; c < D; c++) ac[c] += F * dd[c];
                }
                if (emask) contact_force(i, U, ac);
            }
            for (int c = 0; c < D; c++) A[D * i + c] = kk * ac[c] + (bforce ? bforce[D * i + c] / rho : 0.0);
        }
    } else {
        const double a8 = D == 2 ? 8.0 : 15.0;
#pragma omp parallel for schedule(dynamic, 512)
        for (int64_t i = 0; i < N; i++) {
            if (!keep[i]) continue;
            double t = 0;
            const double *ui = U + D * i;
            FOR_BONDS(i) {
                int k = w_ * 64 + __builtin_ctzll(bits_);
                int64_t j = i + dI[k];
                const double *uj = U + D * j;
                double x0[3], r, g, dd[3], l2 = 0;
                bond_ref(i, k, x0, &r, &g, NULL);
                for (int c = 0; c < D; c++) { dd[c] = x0[c] + (uj[c] - ui[c]); l2 += dd[c] * dd[c]; }
                double e = sqrt(l2) - r;
                if (e / r > s0b && !(edge[i] || edge[j])) { mask[i * W + w_] &= ~(1ull << (k & 63)); continue; }
                t += betak[k] * g * r * e * V;
            }
            th[i] = D / mnode[i] * t;
        }
#pragma omp parallel for schedule(dynamic, 512)
        for (int64_t i = 0; i < N; i++) {
            double ac[3] = {0, 0, 0};
            if (keep[i]) {
                const double *ui = U + D * i, thi = th[i], mi = mnode[i];
                FOR_BONDS(i) {
                    int k = w_ * 64 + __builtin_ctzll(bits_);
                    int64_t j = i + dI[k];
                    const double *uj = U + D * j, thj = th[j], mj = mnode[j];
                    double x0[3], r, g, dd[3], l2 = 0;
                    bond_ref(i, k, x0, &r, &g, NULL);
                    for (int c = 0; c < D; c++) { dd[c] = x0[c] + (uj[c] - ui[c]); l2 += dd[c] * dd[c]; }
                    double l = sqrt(l2), e = l - r;
                    double ti = (D * Kb * thi / mi) * r + (a8 * Gb / mi) * (e - thi * r / D);
                    double tj = (D * Kb * thj / mj) * r + (a8 * Gb / mj) * (e - thj * r / D);
                    double F = betak[k] * g * (ti + tj) / l;
                    for (int c = 0; c < D; c++) ac[c] += F * dd[c];
                }
                if (emask) contact_force(i, U, ac);
            }
            for (int c = 0; c < D; c++) A[D * i + c] = kk * ac[c] + (bforce ? bforce[D * i + c] / rho : 0.0);
        }
    }
}

static int64_t alive_count(void) {                    /* intact bonds with lattice r < delta, both ends */
    int64_t c = 0;
#pragma omp parallel for reduction(+ : c)
    for (int64_t i = 0; i < N * W; i++) c += __builtin_popcountll(mask[i] & cmask[i % W]);
    return c;
}

static double bond_w(int64_t i, int k) {               /* model damage weight: c beta g (TC), om beta (OSB) */
    double x0[3], r, g;
    bond_ref(i, k, x0, &r, &g, NULL);
    return betak[k] * g;
}

static void damage(float *Dm, float *Db, const int64_t *list, int64_t n) {
#pragma omp parallel for schedule(dynamic, 1024)
    for (int64_t p = 0; p < n; p++) {
        int64_t i = list[p];
        double s = 0, sb = 0;
        FOR_BONDS(i) { int k = w_ * 64 + __builtin_ctzll(bits_); s += bond_w(i, k); if (rk[k] < delta - 1e-12 * dx) sb += betak[k]; }
        Dm[p] = (float)(den[i] > 0 ? 1.0 - s / den[i] : 0.0);
        Db[p] = (float)(1.0 - sb / denb[i]);
    }
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: pdlat paramfile\n"); return 1; }
    rho = 8000.0; dtfrac = 0.41; notch_eps = 1e-12; sig = 12e6;
    read_params(argv[1]);
    double t0 = omp_get_wtime();
    delta = m_ * dx;
    V = 1; for (int c = 0; c < D; c++) V *= dx;
    kk = V / rho;
    if (D == 2) nz = 1;
    N = (int64_t)nx * ny * nz;

    /* family offsets (dyn3d.family_offsets, pv); without jitter, g = 0 bonds are dropped */
    int R = (int)ceil(m_ + 0.5), cap = 1;
    for (int c = 0; c < D; c++) cap *= 2 * R + 1;
    off = xalloc(3 * cap * sizeof(int)); half = xalloc(cap * sizeof(int)); dI = xalloc(cap * sizeof(int64_t));
    rk = xalloc(cap * sizeof(double)); betak = xalloc(cap * sizeof(double)); gk = xalloc(cap * sizeof(double));
    phik = xalloc(NS * cap * sizeof(double));
    jit = NULL;
    K = 0;
    for (int a = -R; a <= R; a++) for (int b = -R; b <= R; b++) for (int c = (D == 3 ? -R : 0); c <= (D == 3 ? R : 0); c++) {
        double rn = sqrt((double)(a * a + b * b + c * c));
        if (rn == 0 || rn > m_ + 0.5) continue;
        double beta = (double)(float)(rn <= m_ - 0.5 ? 1.0 : m_ + 0.5 - rn);   /* float32 as dyn3d.make_bonds */
        double q = rn / m_, g = prof ? (1 - q * q > 0 ? 1 - q * q : 0.0) : 1.0;
        if (g <= 0 && strcmp(jitfile, "-") == 0) continue;
        off[3 * K] = a; off[3 * K + 1] = b; off[3 * K + 2] = c;
        rk[K] = rn * dx; betak[K] = beta; gk[K] = g;
        half[K] = a > 0 || (a == 0 && (b > 0 || (b == 0 && c > 0)));
        dI[K] = ((int64_t)a * ny + b) * nz + c;
        double n[3] = {a / rn, b / rn, c / rn};
        mandel(n, phik + NS * K);
        K++;
    }
    W = (K + 63) / 64;
    cmask = xalloc(W * sizeof(uint64_t));
    for (int k = 0; k < K; k++) if (rk[k] < delta - 1e-12 * dx) cmask[k / 64] |= 1ull << (k & 63);

    keep = xalloc(N); edge = xalloc(N); mask = xalloc(N * W * sizeof(uint64_t));
    den = xalloc(N * sizeof(double)); denb = xalloc(N * sizeof(double)); qidx = xalloc(N * sizeof(int32_t));
    int64_t nkeep = 0;
    for (int64_t i = 0; i < N; i++) {
        double x[3]; lattice_x(i, x);
        keep[i] = pcase == 0 ? !(x[0] < 0.05 && fabs(fabs(x[1]) - 0.025) < 1.5e-3 / 2 + notch_eps) : 1;
        nkeep += keep[i];
    }
    int64_t *list = xalloc(nkeep * sizeof(int64_t));
    for (int64_t i = 0, p = 0; i < N; i++) if (keep[i]) list[p++] = i;
    if (strcmp(jitfile, "-")) {
        jit = xalloc(D * N * sizeof(double));
        double *buf = xalloc(D * nkeep * sizeof(double));
        FILE *f = fopen(jitfile, "rb");
        if (!f || fread(buf, sizeof(double), D * nkeep, f) != (size_t)(D * nkeep)) { fprintf(stderr, "bad jitter file\n"); return 1; }
        fclose(f);
        for (int64_t p = 0; p < nkeep; p++) memcpy(jit + D * list[p], buf + D * p, D * sizeof(double));
        free(buf);
    }
    if (pcase == 1) {                                     /* no-fail edge layers and edge traction as body force */
        bforce = xalloc(D * N * sizeof(double));
        for (int64_t i = 0; i < N; i++) {
            double x[3]; node_x(i, x);
            edge[i] = fabs(x[1]) > Ly() / 2 - delta;
            if (x[1] > Ly() / 2 - delta) bforce[D * i + 1] = sig / delta;
            if (x[1] < -Ly() / 2 + delta) bforce[D * i + 1] = -sig / delta;
        }
    }

    if (pcase == 2)                                        /* no-fail platen layers */
        for (int64_t i = 0; i < N; i++) { double x[3]; lattice_x(i, x); edge[i] = fabs(x[1]) > Ly() / 2 - delta; }
    if (contact && !check) emask = xalloc(N * W * sizeof(uint64_t));
    /* bonds, pre-cuts, reference sums; Q per node where the family differs from the bulk one */
    double Mb[NS * NS] = {0}, Nb = 0;
    for (int k = 0; k < K; k++) {
        double wr = c0 * betak[k] * gk[k] * rk[k] * V;
        for (int a = 0; a < NS; a++) for (int b = 0; b < NS; b++) Mb[a * NS + b] += wr * phik[NS * k + a] * phik[NS * k + b];
        Nb += (D - 1.0) / D * wr;
    }
    uint8_t *full = xalloc(N), *trunc = xalloc(N);
    int64_t nexist = 0, ncut = 0;
    if (hyb && model != 0) { fprintf(stderr, "hyb needs model 0 (TC constants)\n"); return 1; }
    if (model == 1 || hyb == 2) mnode = xalloc(N * sizeof(double));
#pragma omp parallel for schedule(dynamic, 256) reduction(+ : nexist, ncut)
    for (int64_t i = 0; i < N; i++) {
        if (!keep[i]) continue;
        int64_t ix, iy, iz; grid_idx(i, &ix, &iy, &iz);
        double xi[3]; node_x(i, xi);
        int all = 1; double dsum = 0, dbs = 0, msum = 0;
        for (int k = 0; k < K; k++) {
            int64_t jx = ix + off[3 * k], jy = iy + off[3 * k + 1], jz = iz + off[3 * k + 2];
            if (jx < 0 || jx >= nx || jy < 0 || jy >= ny || jz < 0 || jz >= nz) { all = 0; continue; }
            int64_t j = i + dI[k];
            if (!keep[j]) {                               /* notch node: its bond counts as broken in the damage */
                all = 0;
                dsum += betak[k] * gk[k]; if (rk[k] < delta - 1e-12 * dx) dbs += betak[k];
                continue;
            }
            double xj[3]; node_x(j, xj);
            int cut = half[k] ? is_cut(xi, xj) : is_cut(xj, xi);
            nexist++; ncut += cut;
            if (!cut) mask[i * W + k / 64] |= 1ull << (k & 63);
            if (emask && (!cut || contact == 2)) emask[i * W + k / 64] |= 1ull << (k & 63);
            double x0[3], r, g;
            bond_ref(i, k, x0, &r, &g, NULL);
            dsum += betak[k] * g; if (rk[k] < delta - 1e-12 * dx) dbs += betak[k];
            msum += betak[k] * g * r * r * V;
        }
        den[i] = dsum; denb[i] = dbs; full[i] = all && !jit; trunc[i] = !all;
        if (model == 1 || hyb == 2) mnode[i] = msum;
    }
    int64_t nsurf = 0, nlayer = 0;
    if (hyb) {                                             /* layer: truncated reference family; Q only there */
        ntype = xalloc(N);
        for (int64_t i = 0; i < N; i++) {
            ntype[i] = (keep[i] && trunc[i]) ? 0 : (uint8_t)hyb;
            nlayer += keep[i] && trunc[i];
            full[i] = !(keep[i] && trunc[i]);
        }
        th = xalloc(N * sizeof(double));
    }
    for (int64_t i = 0; i < N; i++) qidx[i] = (keep[i] && !full[i]) ? (int32_t)(++nsurf) : 0;
    if (model == 0) {
        Qtab = xalloc((nsurf + 1) * NQ * sizeof(double));
        qv = xalloc(N * NS * sizeof(double));
        make_Q(Mb, Nb, Qtab);
#pragma omp parallel for schedule(dynamic, 256)
        for (int64_t i = 0; i < N; i++) {
            if (!qidx[i]) continue;
            int64_t ix, iy, iz; grid_idx(i, &ix, &iy, &iz);
            double M[NS * NS] = {0}, Nn = 0;
            for (int k = 0; k < K; k++) {
                int64_t jx = ix + off[3 * k], jy = iy + off[3 * k + 1], jz = iz + off[3 * k + 2];
                if (jx < 0 || jx >= nx || jy < 0 || jy >= ny || jz < 0 || jz >= nz || !keep[i + dI[k]]) continue;
                double x0[3], r, g, ph[NS];
                bond_ref(i, k, x0, &r, &g, ph);
                double wr = c0 * betak[k] * g * r * V;
                for (int a = 0; a < NS; a++) for (int b = 0; b < NS; b++) M[a * NS + b] += wr * ph[a] * ph[b];
                Nn += (D - 1.0) / D * wr;
            }
            make_Q(M, Nn, Qtab + NQ * (int64_t)qidx[i]);
        }
    } else th = xalloc(N * sizeof(double));
    free(full); free(trunc);
    if (hyb) printf("hybrid %d: TC:S layer nodes %lld (%.2f%% of %lld)\n", hyb, (long long)nlayer,
                    100.0 * nlayer / (double)nkeep, (long long)nkeep);
    double *u = xalloc(D * N * sizeof(double)), *v = xalloc(D * N * sizeof(double)), *a = xalloc(D * N * sizeof(double));
    printf("d %d case %d model %d prof %d surf %d m %g dx %g mm nz %d jitter %s: nodes %lld, bonds %lld (pre-cut %lld), "
           "offsets %d, per-node Q %lld, threads %d, setup %.1f s\n", D, pcase, model, prof, surf, m_, dx * 1e3, nz, jitfile,
           (long long)nkeep, (long long)(nexist / 2), (long long)(ncut / 2), K, (long long)nsurf, omp_get_max_threads(),
           omp_get_wtime() - t0);
    fflush(stdout);

    if (check) {
        FILE *f = fopen(ufile, "rb");
        double *buf = xalloc(D * nkeep * sizeof(double));
        if (!f || fread(buf, sizeof(double), D * nkeep, f) != (size_t)(D * nkeep)) { fprintf(stderr, "short u file\n"); return 1; }
        fclose(f);
        double *bsave = bforce; bforce = NULL;
        for (int64_t p = 0; p < nkeep; p++) memcpy(u + D * list[p], buf + D * p, D * sizeof(double));
        accel(u, a, 0);
        bforce = bsave;
        for (int64_t p = 0; p < nkeep; p++) memcpy(buf + D * p, a + D * list[p], D * sizeof(double));
        f = fopen(afile, "wb"); fwrite(buf, sizeof(double), D * nkeep, f); fclose(f);
        printf("check written (pre-cut %lld)\n", (long long)(ncut / 2));
        return 0;
    }

    double dt = dtin;
    if (dt <= 0) {                                         /* power iteration, 60 iterations, no body force */
        double eps = 1e-9 * dx, lamv = 0;
        double *bsave = bforce; bforce = NULL;
        uint64_t st = 88172645463325252ull;
        for (int64_t i = 0; i < D * N; i++) {
            double u1, u2;
            st ^= st << 13; st ^= st >> 7; st ^= st << 17; u1 = ((st >> 11) + 0.5) / 9007199254740992.0;
            st ^= st << 13; st ^= st >> 7; st ^= st << 17; u2 = ((st >> 11) + 0.5) / 9007199254740992.0;
            v[i] = keep[i / D] ? sqrt(-2 * log(u1)) * cos(6.283185307179586 * u2) : 0.0;
        }
        for (int it = 0; it < 60; it++) {
            double nrm = 0;
            for (int64_t i = 0; i < D * N; i++) nrm += v[i] * v[i];
            nrm = sqrt(nrm);
            for (int64_t i = 0; i < D * N; i++) u[i] = eps * v[i] / nrm;
            accel(u, a, 0);
            lamv = 0;
            for (int64_t i = 0; i < D * N; i++) { double wv = -a[i] / eps; lamv += v[i] / nrm * wv; v[i] = wv; }
        }
        bforce = bsave;
        dt = dtfrac * 2.0 / sqrt(fabs(lamv));
        memset(u, 0, D * N * sizeof(double)); memset(v, 0, D * N * sizeof(double));
        printf("power iteration: omega_max %.6e, dt %.6e (%.1f s)\n", sqrt(fabs(lamv)), dt, omp_get_wtime() - t0);
    }
    /* impact nodes (Kalthoff) */
    const double v0 = 16.5;
    int64_t nimp = 0, *imp = xalloc(nkeep * sizeof(int64_t));
    if (pcase == 0)
        for (int64_t p = 0; p < nkeep; p++) {
            double x[3]; node_x(list[p], x);
            if (x[0] < 3 * dx && fabs(x[1]) < 0.025 - 1.5e-3 / 2) imp[nimp++] = list[p];
        }
    int64_t ntop = 0, nbot = 0, *top = xalloc(nkeep * sizeof(int64_t)), *bot = xalloc(nkeep * sizeof(int64_t)), pin = -1;
    if (pcase == 2) {
        double best = 1e30, xc = nx * dx / 2;
        for (int64_t p = 0; p < nkeep; p++) {
            double x[3]; lattice_x(list[p], x);
            if (x[1] > Ly() / 2 - delta) top[ntop++] = list[p];
            if (x[1] < -Ly() / 2 + delta) {
                bot[nbot++] = list[p];
                if (x[1] < -Ly() / 2 + dx && fabs(x[0] - xc) < best) { best = fabs(x[0] - xc); pin = list[p]; }
            }
        }
        printf("compression: %lld top, %lld bottom platen nodes, vload %g m/s, tramp %g us, damp %g 1/s, contact %d (cc %g)\n",
               (long long)ntop, (long long)nbot, vload, tramp * 1e6, damp, contact, cc);
    }
    int64_t nsteps = (int64_t)ceil(T / dt), ss[17];
    for (int s = 0; s < nsnap; s++) ss[s] = llround(snapt[s] / dt);
    ss[nsnap] = nsteps;
    int ns_all = nsnap + 1;
    float *Dm = xalloc((size_t)ns_all * nkeep * sizeof(float)), *Db = xalloc((size_t)ns_all * nkeep * sizeof(float));
    double st_[17];
    int tip_every = 20, ntip = 0;
    double *tips = xalloc((nsteps / tip_every + 2) * 2 * sizeof(double));
    float *tmpm = pcase == 1 ? xalloc(nkeep * sizeof(float)) : NULL, *tmpb = pcase == 1 ? xalloc(nkeep * sizeof(float)) : NULL;
    int64_t alive0 = alive_count();
    for (int64_t p = 0; p < nimp; p++) v[D * imp[p]] = v0;
    accel(u, a, 1);
    double tl = omp_get_wtime();
    int snap = 0;
    for (int64_t step = 1; step <= nsteps; step++) {
        double tm = (step - 0.5) * dt, vp = pcase == 2 ? -vload * (tramp > 0 && tm < tramp ? tm / tramp : 1.0) : 0.0;
        for (int64_t i = 0; i < D * N; i++) v[i] += 0.5 * dt * (a[i] - damp * v[i]);
        for (int64_t p = 0; p < nimp; p++) v[D * imp[p]] = v0;
        for (int64_t p = 0; p < ntop; p++) v[D * top[p] + 1] = vp;
        for (int64_t p = 0; p < nbot; p++) v[D * bot[p] + 1] = 0.0;
        if (pin >= 0) v[D * pin] = 0.0;
        for (int64_t i = 0; i < D * N; i++) u[i] += dt * v[i];
        accel(u, a, 1);
        for (int64_t i = 0; i < D * N; i++) v[i] = (v[i] + 0.5 * dt * a[i]) / (1 + 0.5 * dt * damp);
        for (int64_t p = 0; p < nimp; p++) v[D * imp[p]] = v0;
        for (int64_t p = 0; p < ntop; p++) v[D * top[p] + 1] = vp;
        for (int64_t p = 0; p < nbot; p++) v[D * bot[p] + 1] = 0.0;
        if (pin >= 0) v[D * pin] = 0.0;
        if (pcase == 2 && step % tip_every == 0) {             /* reaction on the top platen, N per m thickness */
            double F = 0;
            for (int64_t p = 0; p < ntop; p++) F += a[D * top[p] + 1];
            tips[2 * ntip] = step * dt; tips[2 * ntip + 1] = F * rho * V / (D == 3 ? nz * dx : 1.0); ntip++;
        }
        while (snap < ns_all && step == ss[snap]) {
            damage(Dm + (size_t)snap * nkeep, Db + (size_t)snap * nkeep, list, nkeep); st_[snap] = step * dt; snap++;
        }
        if (pcase == 1 && step % tip_every == 0) {
            damage(tmpm, tmpb, list, nkeep);
            double xt = 0;
            for (int64_t p = 0; p < nkeep; p++) {
                if (tmpm[p] <= 0.35) continue;
                double x[3]; node_x(list[p], x);
                if (fabs(x[1]) < 0.018 && x[0] > xt) xt = x[0];
            }
            tips[2 * ntip] = step * dt; tips[2 * ntip + 1] = xt; ntip++;
        }
        if (step % 200 == 0 || step == nsteps) {
            printf("  step %lld/%lld  t=%.1f us  broken=%lld  wall=%.0fs\n", (long long)step, (long long)nsteps, step * dt * 1e6,
                   (long long)((alive0 - alive_count()) / 2), omp_get_wtime() - tl);
            fflush(stdout);
        }
    }
    FILE *f = fopen(out, "wb");
    int32_t dd = D, ns32 = snap; int64_t broken = (alive0 - alive_count()) / 2; int32_t nt = ntip;
    fwrite(&nkeep, 8, 1, f); fwrite(&dd, 4, 1, f); fwrite(&ns32, 4, 1, f); fwrite(st_, 8, snap, f); fwrite(&dt, 8, 1, f);
    float *buf = xalloc(D * nkeep * sizeof(float));
    for (int64_t p = 0; p < nkeep; p++) { double x[3]; node_x(list[p], x); for (int c = 0; c < D; c++) buf[D * p + c] = (float)x[c]; }
    fwrite(buf, 4, D * nkeep, f);
    for (int64_t p = 0; p < nkeep; p++) for (int c = 0; c < D; c++) buf[D * p + c] = (float)u[D * list[p] + c];
    fwrite(buf, 4, D * nkeep, f);
    fwrite(Dm, 4, (size_t)snap * nkeep, f); fwrite(Db, 4, (size_t)snap * nkeep, f);
    fwrite(&broken, 8, 1, f); fwrite(&nt, 4, 1, f); fwrite(tips, 8, 2 * ntip, f);
    fclose(f);
    printf("wrote %s, total %.0f s\n", out, omp_get_wtime() - t0);
    return 0;
}
