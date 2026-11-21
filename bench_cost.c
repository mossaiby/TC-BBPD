/* Compiled cost comparison of one internal-force evaluation: BB-PD, OSB-PD (LPS), TC-BBPD.
 * Typical PD code layout: per-node full family list (CSR, each bond stored at both ends),
 * single thread, no atomics, bond geometry recomputed in each pass.
 *   BB : 1 pass  (stretch -> force)
 *   OSB: 2 passes (pass 1: theta_i = sum omega r e V;          pass 2: force with theta_i, theta_j)
 *   TC : 2 passes (pass 1: S_i = sum w s n(x)n, D(D+1)/2 comps; pass 2: force with s_perp_i, s_perp_j)
 * Build: gcc -O3 -march=native -DD=2 bench_cost.c -o bench2 -lm   (and -DD=3); add -fopenmp for the threaded build
 * (CSR: one thread per node range, no races; store-once: atomic scatter).  Threads: OMP_NUM_THREADS.
 * Run:   bench2 <nodes per side> <m> <reps>
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef D
#define D 2
#endif
#define NS (D * (D + 1) / 2)

static double now(void) { struct timespec t; timespec_get(&t, TIME_UTC); return t.tv_sec + 1e-9 * t.tv_nsec; }

int n, nb, *ptr, *nbr;
double *X, *u, *f, *r0, *nn;      /* nn: NS products n_a n_b (off-diagonal doubled) per bond */
double *theta, *mw, *S, *N, *ir, *A, *B;   /* A, B: OSB per-node coefficients */

static void build(int L, int m) {
    n = 1; for (int k = 0; k < D; k++) n *= L;
    X = malloc(sizeof(double) * n * D); u = malloc(sizeof(double) * n * D); f = malloc(sizeof(double) * n * D);
    for (int i = 0; i < n; i++) { int t = i; for (int k = 0; k < D; k++) { X[i * D + k] = t % L; t /= L; } }
    int R = m, cap = 0, offs[4096][3], no = 0;
    for (int a = -R; a <= R; a++) for (int b = -R; b <= R; b++) for (int c = (D == 3 ? -R : 0); c <= (D == 3 ? R : 0); c++) {
        int r2 = a * a + b * b + c * c; if (r2 == 0 || r2 > m * m) continue;
        offs[no][0] = a; offs[no][1] = b; offs[no][2] = c; no++; }
    ptr = malloc(sizeof(int) * (n + 1)); nbr = malloc(sizeof(int) * (size_t)n * no);
    ptr[0] = 0;
    for (int i = 0; i < n; i++) {
        int x[3] = {0, 0, 0}, t = i; for (int k = 0; k < D; k++) { x[k] = t % L; t /= L; }
        int cnt = ptr[i];
        for (int o = 0; o < no; o++) {
            int y[3], ok = 1, j = 0, mul = 1;
            for (int k = 0; k < D; k++) { y[k] = x[k] + offs[o][k]; if (y[k] < 0 || y[k] >= L) ok = 0; }
            if (!ok) continue;
            for (int k = 0; k < D; k++) { j += y[k] * mul; mul *= L; }
            nbr[cnt++] = j;
        }
        ptr[i + 1] = cnt;
    }
    nb = ptr[n]; (void)cap;
    r0 = malloc(sizeof(double) * nb); ir = malloc(sizeof(double) * nb);
    A = malloc(sizeof(double) * n); B = malloc(sizeof(double) * n); nn = malloc(sizeof(double) * (size_t)nb * NS);
    theta = calloc(n, sizeof(double)); mw = calloc(n, sizeof(double));
    S = calloc((size_t)n * NS, sizeof(double)); N = calloc(n, sizeof(double));
    for (int i = 0; i < n; i++) for (int p = ptr[i]; p < ptr[i + 1]; p++) {
        int j = nbr[p]; double d[3], r = 0;
        for (int k = 0; k < D; k++) { d[k] = X[j * D + k] - X[i * D + k]; r += d[k] * d[k]; }
        r = sqrt(r); r0[p] = r; ir[p] = 1 / r; mw[i] += r * r; N[i] += 0.5 * r;
        int q = 0; for (int a = 0; a < D; a++) for (int b = a; b < D; b++) nn[(size_t)p * NS + q++] = d[a] * d[b] / (r * r) * (a == b ? 1 : 2);
    }
    srand(1); for (int i = 0; i < n * D; i++) u[i] = 1e-3 * (rand() / (double)RAND_MAX - 0.5);
}

static inline double geom(int i, int j, double *e) {   /* deformed bond vector and length */
    double l = 0; for (int k = 0; k < D; k++) { e[k] = X[j * D + k] + u[j * D + k] - X[i * D + k] - u[i * D + k]; l += e[k] * e[k]; }
    return sqrt(l);
}

static void bb(void) {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) { double fi[3] = {0, 0, 0};
        for (int p = ptr[i]; p < ptr[i + 1]; p++) { double e[3], l = geom(i, nbr[p], e), F = (l - r0[p]) * ir[p] / l;
            for (int k = 0; k < D; k++) fi[k] += F * e[k]; }
        for (int k = 0; k < D; k++) f[i * D + k] = fi[k]; }
}

static void osb(void) {
    const double K = 1, G = 0.6;
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) { double t = 0;
        for (int p = ptr[i]; p < ptr[i + 1]; p++) { double e[3], l = geom(i, nbr[p], e); t += r0[p] * (l - r0[p]); }
        double th = 3 * t / mw[i]; A[i] = th * (3 * K - 5 * G) / mw[i]; B[i] = 15 * G / mw[i]; }
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) { double fi[3] = {0, 0, 0}, Ai = A[i], Bi = B[i];
        for (int p = ptr[i]; p < ptr[i + 1]; p++) { int j = nbr[p]; double e[3], l = geom(i, j, e), r = r0[p];
            double F = (r * (Ai + A[j]) + (l - r) * (Bi + B[j])) / l;
            for (int k = 0; k < D; k++) fi[k] += F * e[k]; }
        for (int k = 0; k < D; k++) f[i * D + k] = fi[k]; }
}

static void tc(void) {
    const double zeta = 0.2;
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) { double Si[NS] = {0};
        for (int p = ptr[i]; p < ptr[i + 1]; p++) { double e[3], l = geom(i, nbr[p], e), ws = l - r0[p];  /* = c r s V */
            int q = 0; for (int a = 0; a < D; a++) for (int b = a; b < D; b++, q++) Si[q] += ws * nn[(size_t)p * NS + q] * (a == b ? 1 : 0.5); }
        for (int q = 0; q < NS; q++) S[(size_t)i * NS + q] = Si[q] / N[i]; }
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) { double fi[3] = {0, 0, 0}, *Si = S + (size_t)i * NS, trI = 0;
        { int q = 0; for (int a = 0; a < D; a++) for (int b = a; b < D; b++, q++) if (a == b) trI += Si[q]; }
        for (int p = ptr[i]; p < ptr[i + 1]; p++) { int j = nbr[p]; double e[3], l = geom(i, j, e), r = r0[p];
            double *Sj = S + (size_t)j * NS, *w = nn + (size_t)p * NS, pI = trI, pJ = 0; int q = 0;
            for (int a = 0; a < D; a++) for (int b = a; b < D; b++, q++) { if (a == b) pJ += Sj[q]; pI -= w[q] * Si[q]; pJ -= w[q] * Sj[q]; }
            double F = ((l - r) * ir[p] + 0.5 * zeta * (pI + pJ)) / l;
            for (int k = 0; k < D; k++) fi[k] += F * e[k]; }
        for (int k = 0; k < D; k++) f[i * D + k] = fi[k]; }
}

/* Folded form (external suggestion): q_i = (zeta/2N_i) [(tr S_i) I - S_i] in Voigt form, off-diagonals x2;
 * coupling = (q_i + q_j) . nn  -> one contraction per bond, no trace work in the bond loop. */
double *Q;
static void tc_q(void) {
    const double zeta = 0.2;
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) { double Si[NS] = {0}, tr = 0;
        for (int p = ptr[i]; p < ptr[i + 1]; p++) { double e[3], l = geom(i, nbr[p], e), ws = l - r0[p];
            int q = 0; for (int a = 0; a < D; a++) for (int b = a; b < D; b++, q++) Si[q] += ws * nn[(size_t)p * NS + q] * (a == b ? 1 : 0.5); }
        double al = 0.5 * zeta / N[i]; int q = 0;
        for (int a = 0; a < D; a++) for (int b = a; b < D; b++, q++) if (a == b) tr += Si[q];
        q = 0; for (int a = 0; a < D; a++) for (int b = a; b < D; b++, q++)
            Q[(size_t)i * NS + q] = (a == b) ? al * (tr - Si[q]) : -al * Si[q]; }
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) { double fi[3] = {0, 0, 0}, *Qi = Q + (size_t)i * NS;
        for (int p = ptr[i]; p < ptr[i + 1]; p++) { int j = nbr[p]; double e[3], l = geom(i, j, e), *Qj = Q + (size_t)j * NS, *w = nn + (size_t)p * NS, c = 0;
            for (int q = 0; q < NS; q++) c += (Qi[q] + Qj[q]) * w[q];
            double F = ((l - r0[p]) * ir[p] + c) / l;
            for (int k = 0; k < D; k++) fi[k] += F * e[k]; }
        for (int k = 0; k < D; k++) f[i * D + k] = fi[k]; }
}

/* Same model, reference direction n recomputed from X instead of a stored n(x)n per bond. */
static void tc_fly(void) {
    const double zeta = 0.2;
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) { double Si[NS] = {0};
        for (int p = ptr[i]; p < ptr[i + 1]; p++) { int j = nbr[p]; double e[3], l = geom(i, j, e), ir2 = ir[p] * ir[p];
            double ws = (l - r0[p]) * ir2, x[3];
            for (int k = 0; k < D; k++) x[k] = X[j * D + k] - X[i * D + k];
            int q = 0; for (int a = 0; a < D; a++) for (int b = a; b < D; b++, q++) Si[q] += ws * x[a] * x[b]; }
        double iN = 1 / N[i]; for (int q = 0; q < NS; q++) S[(size_t)i * NS + q] = Si[q] * iN; }
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) { double fi[3] = {0, 0, 0}, *Si = S + (size_t)i * NS, trI = 0;
        { int q = 0; for (int a = 0; a < D; a++) for (int b = a; b < D; b++, q++) if (a == b) trI += Si[q]; }
        for (int p = ptr[i]; p < ptr[i + 1]; p++) { int j = nbr[p]; double e[3], l = geom(i, j, e), x[3], ir2 = ir[p] * ir[p];
            for (int k = 0; k < D; k++) x[k] = X[j * D + k] - X[i * D + k];
            double *Sj = S + (size_t)j * NS, qI = 0, qJ = 0, trJ = 0; int q = 0;
            for (int a = 0; a < D; a++) for (int b = a; b < D; b++, q++) { double xx = x[a] * x[b] * (a == b ? 1 : 2);
                if (a == b) { trJ += Sj[q]; }
                qI += xx * Si[q]; qJ += xx * Sj[q]; }
            double F = ((l - r0[p]) * ir[p] + 0.5 * zeta * (trI + trJ - (qI + qJ) * ir2)) / l;
            for (int k = 0; k < D; k++) fi[k] += F * e[k]; }
        for (int k = 0; k < D; k++) f[i * D + k] = fi[k]; }
}

/* ---------------- store-once layout (phase 5 step 1): each bond once (i < j, sorted by i), symmetric scatter.
 * Half the bond storage (index, r0, 1/r0, n(x)n) and half the geometry work; the price is a scatter to j
 * (needs atomics or colouring when threaded). */
int nh, *hI, *hJ;
double *hr0, *hir, *hnn;
static void build_half(void) {
    nh = 0; for (int i = 0; i < n; i++) for (int p = ptr[i]; p < ptr[i + 1]; p++) if (nbr[p] > i) nh++;
    hI = malloc(sizeof(int) * nh); hJ = malloc(sizeof(int) * nh);
    hr0 = malloc(sizeof(double) * nh); hir = malloc(sizeof(double) * nh); hnn = malloc(sizeof(double) * (size_t)nh * NS);
    int h = 0;
    for (int i = 0; i < n; i++) for (int p = ptr[i]; p < ptr[i + 1]; p++) if (nbr[p] > i) {
        hI[h] = i; hJ[h] = nbr[p]; hr0[h] = r0[p]; hir[h] = ir[p];
        for (int q = 0; q < NS; q++) hnn[(size_t)h * NS + q] = nn[(size_t)p * NS + q];
        h++; }
}

static void bb_h(void) {
    for (int k = 0; k < n * D; k++) f[k] = 0;
#pragma omp parallel for schedule(static)
    for (int h = 0; h < nh; h++) { int i = hI[h], j = hJ[h]; double e[3], l = geom(i, j, e), F = (l - hr0[h]) * hir[h] / l;
        for (int k = 0; k < D; k++) { 
#pragma omp atomic
            f[i * D + k] += F * e[k];
#pragma omp atomic
            f[j * D + k] -= F * e[k]; } }
}

static void osb_h(void) {
    const double K = 1, G = 0.6;
    for (int i = 0; i < n; i++) theta[i] = 0;
#pragma omp parallel for schedule(static)
    for (int h = 0; h < nh; h++) { double e[3], l = geom(hI[h], hJ[h], e), t = hr0[h] * (l - hr0[h]); 
#pragma omp atomic
        theta[hI[h]] += t;
#pragma omp atomic
        theta[hJ[h]] += t; }
    for (int i = 0; i < n; i++) { double th = 3 * theta[i] / mw[i]; A[i] = th * (3 * K - 5 * G) / mw[i]; B[i] = 15 * G / mw[i]; }
    for (int k = 0; k < n * D; k++) f[k] = 0;
#pragma omp parallel for schedule(static)
    for (int h = 0; h < nh; h++) { int i = hI[h], j = hJ[h]; double e[3], l = geom(i, j, e), r = hr0[h];
        double F = (r * (A[i] + A[j]) + (l - r) * (B[i] + B[j])) / l;
        for (int k = 0; k < D; k++) { 
#pragma omp atomic
            f[i * D + k] += F * e[k];
#pragma omp atomic
            f[j * D + k] -= F * e[k]; } }
}

static void tc_h(void) {                       /* folded form, as tc_q */
    const double zeta = 0.2;
    for (size_t k = 0; k < (size_t)n * NS; k++) S[k] = 0;
#pragma omp parallel for schedule(static)
    for (int h = 0; h < nh; h++) { int i = hI[h], j = hJ[h]; double e[3], l = geom(i, j, e), ws = l - hr0[h], *w = hnn + (size_t)h * NS;
        int q = 0; for (int a = 0; a < D; a++) for (int b = a; b < D; b++, q++) { double c = ws * w[q] * (a == b ? 1 : 0.5);
            
#pragma omp atomic
            S[(size_t)i * NS + q] += c;
#pragma omp atomic
            S[(size_t)j * NS + q] += c; } }
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) { double *Si = S + (size_t)i * NS, tr = 0, al = 0.5 * zeta / N[i]; int q = 0;
        for (int a = 0; a < D; a++) for (int b = a; b < D; b++, q++) if (a == b) tr += Si[q];
        q = 0; for (int a = 0; a < D; a++) for (int b = a; b < D; b++, q++)
            Q[(size_t)i * NS + q] = (a == b) ? al * (tr - Si[q]) : -al * Si[q]; }
    for (int k = 0; k < n * D; k++) f[k] = 0;
#pragma omp parallel for schedule(static)
    for (int h = 0; h < nh; h++) { int i = hI[h], j = hJ[h]; double e[3], l = geom(i, j, e), *Qi = Q + (size_t)i * NS,
        *Qj = Q + (size_t)j * NS, *w = hnn + (size_t)h * NS, c = 0;
        for (int q = 0; q < NS; q++) c += (Qi[q] + Qj[q]) * w[q];
        double F = ((l - hr0[h]) * hir[h] + c) / l;
        for (int k = 0; k < D; k++) { 
#pragma omp atomic
            f[i * D + k] += F * e[k];
#pragma omp atomic
            f[j * D + k] -= F * e[k]; } }
}

/* ---------------- CPU kernels without the stored n(x)n table (phase 5 follow-up).
 * The stored table (NS doubles per bond) makes the TC kernels memory-bound from ~4 threads on.
 *   tc_qf : folded form, CSR pull, n(x)n recomputed from X (reads only nbr, r0, 1/r0 per bond, as OSB)
 *   tc_q32: folded form, CSR pull, n(x)n stored in float (half the table traffic)
 *   tc_hf : folded form, store-once with atomic scatter, n(x)n recomputed from X */
float *nn32;
static inline void xvec(int i, int j, double *x) { for (int k = 0; k < D; k++) x[k] = X[j * D + k] - X[i * D + k]; }
static inline void q_from_S(void) {
    const double zeta = 0.2;
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) { double *Si = S + (size_t)i * NS, tr = 0, al = 0.5 * zeta / N[i]; int q = 0;
        for (int a = 0; a < D; a++) for (int b = a; b < D; b++, q++) if (a == b) tr += Si[q];
        q = 0; for (int a = 0; a < D; a++) for (int b = a; b < D; b++, q++)
            Q[(size_t)i * NS + q] = (a == b) ? al * (tr - Si[q]) : -al * Si[q]; }
}
static void tc_qf(void) {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) { double Si[NS] = {0};
        for (int p = ptr[i]; p < ptr[i + 1]; p++) { int j = nbr[p]; double e[3], x[3], l = geom(i, j, e), ws = (l - r0[p]) * ir[p] * ir[p];
            xvec(i, j, x);
            int q = 0; for (int a = 0; a < D; a++) for (int b = a; b < D; b++, q++) Si[q] += ws * x[a] * x[b]; }
        for (int q = 0; q < NS; q++) S[(size_t)i * NS + q] = Si[q]; }
    q_from_S();
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) { double fi[3] = {0, 0, 0}, *Qi = Q + (size_t)i * NS;
        for (int p = ptr[i]; p < ptr[i + 1]; p++) { int j = nbr[p]; double e[3], x[3], l = geom(i, j, e), *Qj = Q + (size_t)j * NS, c = 0;
            xvec(i, j, x);
            int q = 0; for (int a = 0; a < D; a++) for (int b = a; b < D; b++, q++) c += (Qi[q] + Qj[q]) * x[a] * x[b] * (a == b ? 1 : 2);
            double F = ((l - r0[p]) * ir[p] + c * ir[p] * ir[p]) / l;
            for (int k = 0; k < D; k++) fi[k] += F * e[k]; }
        for (int k = 0; k < D; k++) f[i * D + k] = fi[k]; }
}
static void tc_q32(void) {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) { double Si[NS] = {0};
        for (int p = ptr[i]; p < ptr[i + 1]; p++) { double e[3], l = geom(i, nbr[p], e), ws = l - r0[p]; const float *w = nn32 + (size_t)p * NS;
            int q = 0; for (int a = 0; a < D; a++) for (int b = a; b < D; b++, q++) Si[q] += ws * w[q] * (a == b ? 1 : 0.5); }
        for (int q = 0; q < NS; q++) S[(size_t)i * NS + q] = Si[q]; }
    q_from_S();
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) { double fi[3] = {0, 0, 0}, *Qi = Q + (size_t)i * NS;
        for (int p = ptr[i]; p < ptr[i + 1]; p++) { int j = nbr[p]; double e[3], l = geom(i, j, e), *Qj = Q + (size_t)j * NS, c = 0;
            const float *w = nn32 + (size_t)p * NS;
            for (int q = 0; q < NS; q++) c += (Qi[q] + Qj[q]) * w[q];
            double F = ((l - r0[p]) * ir[p] + c) / l;
            for (int k = 0; k < D; k++) fi[k] += F * e[k]; }
        for (int k = 0; k < D; k++) f[i * D + k] = fi[k]; }
}
static void tc_hf(void) {
    for (size_t k = 0; k < (size_t)n * NS; k++) S[k] = 0;
#pragma omp parallel for schedule(static)
    for (int h = 0; h < nh; h++) { int i = hI[h], j = hJ[h]; double e[3], x[3], l = geom(i, j, e), ws = (l - hr0[h]) * hir[h] * hir[h];
        xvec(i, j, x);
        int q = 0; for (int a = 0; a < D; a++) for (int b = a; b < D; b++, q++) { double c = ws * x[a] * x[b];
#pragma omp atomic
            S[(size_t)i * NS + q] += c;
#pragma omp atomic
            S[(size_t)j * NS + q] += c; } }
    q_from_S();
    for (int k = 0; k < n * D; k++) f[k] = 0;
#pragma omp parallel for schedule(static)
    for (int h = 0; h < nh; h++) { int i = hI[h], j = hJ[h]; double e[3], x[3], l = geom(i, j, e), *Qi = Q + (size_t)i * NS,
        *Qj = Q + (size_t)j * NS, c = 0;
        xvec(i, j, x);
        int q = 0; for (int a = 0; a < D; a++) for (int b = a; b < D; b++, q++) c += (Qi[q] + Qj[q]) * x[a] * x[b] * (a == b ? 1 : 2);
        double F = ((l - hr0[h]) * hir[h] + c * hir[h] * hir[h]) / l;
        for (int k = 0; k < D; k++) {
#pragma omp atomic
            f[i * D + k] += F * e[k];
#pragma omp atomic
            f[j * D + k] -= F * e[k]; } }
}

static double maxdiff(void (*a)(void), void (*b)(void)) {
    double *fa = malloc(sizeof(double) * n * D), d = 0, mg = 0;
    a(); for (int i = 0; i < n * D; i++) fa[i] = f[i];
    b(); for (int i = 0; i < n * D; i++) { d = fmax(d, fabs(f[i] - fa[i])); mg = fmax(mg, fabs(fa[i])); }
    free(fa); return d / mg;
}

static double timeit(void (*fn)(void), int reps) {
    fn(); double best = 1e30;
    for (int k = 0; k < reps; k++) { double t0 = now(); fn(); double t = now() - t0; if (t < best) best = t; }
    return best;
}

int main(int argc, char **argv) {
    int L = atoi(argv[1]), m = atoi(argv[2]), reps = atoi(argv[3]);
    build(L, m);
    double *f1 = malloc(sizeof(double) * n * D), err = 0, mag = 0;
    tc(); for (int i = 0; i < n * D; i++) f1[i] = f[i];
    Q = malloc(sizeof(double) * (size_t)n * NS);
    double errq = 0; tc_q(); for (int i = 0; i < n * D; i++) errq = fmax(errq, fabs(f[i] - f1[i]));
    tc_fly(); for (int i = 0; i < n * D; i++) { err = fmax(err, fabs(f[i] - f1[i])); mag = fmax(mag, fabs(f1[i])); }
    double tb = timeit(bb, reps), to = timeit(osb, reps), tt = timeit(tc, reps), tf = timeit(tc_fly, reps), tq = timeit(tc_q, reps);
    printf("%dD L=%d m=%d nodes=%d bonds=%d | BB %.1f  OSB %.1f  TC(stored nn) %.1f  TC(on the fly) %.1f ms | "
           "OSB/BB %.2f  TC/BB %.2f  TC/OSB %.2f (stored) %.2f (fly) | check %.1e | TC folded-q %.1f ms, TC/folded %.2f, check %.1e\n",
           D, L, m, n, nb, tb * 1e3, to * 1e3, tt * 1e3, tf * 1e3, to / tb, tf / tb, tt / to, tf / to, err / mag, tq * 1e3, tt / tq, errq / mag);
    build_half();
    double eb = maxdiff(bb, bb_h), eo = maxdiff(osb, osb_h), et = maxdiff(tc_q, tc_h);
    double hb = timeit(bb_h, reps), ho = timeit(osb_h, reps), ht = timeit(tc_h, reps);
    printf("   store-once: BB %.1f  OSB %.1f  TC %.1f ms | speed-up vs CSR: BB %.2f  OSB %.2f  TC %.2f | "
           "TC/OSB %.2f  TC/BB %.2f | check %.1e %.1e %.1e | memory per bond %d -> %d bytes\n",
           hb * 1e3, ho * 1e3, ht * 1e3, tb / hb, to / ho, tq / ht, ht / ho, ht / hb, eb, eo, et,
           2 * (int)(sizeof(int) + (2 + NS) * sizeof(double)), (int)(2 * sizeof(int) + (2 + NS) * sizeof(double)));
    nn32 = malloc(sizeof(float) * (size_t)nb * NS);
    for (size_t k = 0; k < (size_t)nb * NS; k++) nn32[k] = (float)nn[k];
    double e1 = maxdiff(tc_q, tc_qf), e2 = maxdiff(tc_q, tc_q32), e3 = maxdiff(tc_q, tc_hf);
    double t1 = timeit(tc_qf, reps), t2 = timeit(tc_q32, reps), t3 = timeit(tc_hf, reps);
    double bo = fmin(to, ho), bt = fmin(fmin(fmin(tq, ht), fmin(t1, t2)), fmin(t3, fmin(tt, tf)));
    printf("   no nn table: TC folded-fly %.1f  folded-float-nn %.1f  store-once-fly %.1f ms | vs folded CSR %.2f %.2f %.2f | "
           "best TC/best OSB %.2f | check %.1e %.1e %.1e\n",
           t1 * 1e3, t2 * 1e3, t3 * 1e3, tq / t1, tq / t2, tq / t3, bt / bo, e1, e2, e3);
    return 0;
}
