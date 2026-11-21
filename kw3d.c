/* kw3d.c -- matrix-free lattice solver for the 3D Kalthoff-Winkler runs (TC, TC:LPS, OSB), same model and
   set-up as dyn3d.py (kalthoff), for grids the Python solver cannot hold.

   Every bond is a lattice offset, so r, beta, g and the direction tensor phi are tables over the K family
   offsets.  Per node only one bit per family bond is stored (intact / broken-or-absent), so memory is
   about 160 B per node instead of ~75 B per bond.  Pull layout: each node loops over its own family (each
   bond is evaluated at both ends; the two ends compute bit-identical stretches, so breaking stays symmetric).

   Model formulas (dyn3d.py):
     TC:  s = (l - r)/r,  S_i = sum cb r V s phi,  q_i = Q_i S_i,  F = cb (s + phi.(q_i + q_j)),
          Q_i = M_i^-1 (C - M_i/2) M_i^-1 (surface, tc:LPS)  or  zeta/(2 N_i) A  (tc),
          M_i = sum cb r V phi phi^T, N_i = 2/3 sum cb r V, sums over all bonds incl. the pre-cut ones.
     OSB: e = l - r, th_i = 3/m_i sum beta r e V, t_i = (3 K th_i/m_i) r + (a G/m_i)(e - th_i r/3), a = 15,
          F = beta (t_i + t_j).
     a_i = V/rho sum F (x_j - x_i)/l.   Break when s > s0 (checked at the start of every force evaluation).

   Usage: kw3d model m dx thick T c zeta s0 lam mu K G dt out        (model 0 tc, 1 tc:LPS, 2 osb; dt 0 = power
                                                                      iteration as in dyn3d.omega_max)
          kw3d ... out check ufile afile                             (accel at u from ufile, no breaking)
   Output (binary): int64 n, int32 nsnap, double snap_t[nsnap], double dt, float X[n][3], float u[n][3],
                    float dmg[nsnap][n], int64 broken (bonds broken, counted once, pre-cut excluded)
   Build: gcc -O3 -march=native -fopenmp kw3d.c -o kw3d.exe -lm */
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SQ2 1.4142135623730951
static int model, K, W, nx, ny, nz;
static int64_t N;
static double m_, dx, V, rho = 8000.0, s0, c0, zeta, lam, muL, Kb, Gb, kk;
static int *ox, *oy, *oz, *half;
static int64_t *dI;
static double *rk, *cbk, *phik;           /* per offset: r (m), cb = c beta g (TC) or beta (OSB), phi[6] */
static uint8_t *keep;
static uint64_t *mask;                    /* W words per node */
static double *qv, *th, *mnode, *den, *Qtab;
static int32_t *qidx;

static void *xalloc(size_t n) {
    void *p = calloc(1, n ? n : 1);
    if (!p) { fprintf(stderr, "out of memory (%llu bytes)\n", n); exit(1); }
    return p;
}

static void node_xyz(int64_t i, double *x) {
    int64_t iz = i % nz, iy = (i / nz) % ny, ix = i / ((int64_t)ny * nz);
    x[0] = 0.0 + (ix + 0.5) * dx; x[1] = -0.1 + (iy + 0.5) * dx; x[2] = 0.0 + (iz + 0.5) * dx;
}

static int sgn(double a) { return (a > 0) - (a < 0); }

static int is_cut(const double *xi, const double *xj) {   /* D2.cut_bonds for y = +-25 mm, x in [-1, 50 mm] */
    for (int c = 0; c < 2; c++) {
        double yc = c ? -0.025 : 0.025, yi = xi[1] - yc, yj = xj[1] - yc;
        if (sgn(yi) == sgn(yj)) continue;
        volatile double t = yi / (yi - yj), p = t * (xj[0] - xi[0]);   /* no FMA: ties at the tip as numpy */
        double xc = xi[0] + p;
        if (xc >= -1.0 && xc <= 0.05) return 1;
    }
    return 0;
}

static int inv6(const double *A, double *B) {             /* Gauss-Jordan with partial pivoting */
    double M[6][12];
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 12; j++) M[i][j] = j < 6 ? A[i * 6 + j] : (j - 6 == i);
    for (int c = 0; c < 6; c++) {
        int p = c;
        for (int r = c + 1; r < 6; r++) if (fabs(M[r][c]) > fabs(M[p][c])) p = r;
        if (fabs(M[p][c]) < 1e-300) return 1;
        if (p != c) for (int j = 0; j < 12; j++) { double t = M[p][j]; M[p][j] = M[c][j]; M[c][j] = t; }
        double d = 1.0 / M[c][c];
        for (int j = 0; j < 12; j++) M[c][j] *= d;
        for (int r = 0; r < 6; r++)
            if (r != c && M[r][c] != 0.0) { double f = M[r][c]; for (int j = 0; j < 12; j++) M[r][j] -= f * M[c][j]; }
    }
    for (int i = 0; i < 6; i++) for (int j = 0; j < 6; j++) B[i * 6 + j] = M[i][j + 6];
    return 0;
}

/* Q from the node sums (M: 6x6, Nn = 2/3 sum w) into packed upper-triangular 21 */
static void make_Q(const double *M, double Nn, double *Qp) {
    double Q[36];
    if (model == 1) {
        double Mi[36], T[36], C[36] = {0};
        for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) C[a * 6 + b] = lam;
        for (int a = 0; a < 6; a++) C[a * 6 + a] += 2 * muL;
        if (inv6(M, Mi)) {
            fprintf(stderr, "singular M: diag %g %g %g %g %g %g\n", M[0], M[7], M[14], M[21], M[28], M[35]); exit(1); }
        for (int a = 0; a < 36; a++) C[a] -= 0.5 * M[a];
        for (int a = 0; a < 6; a++) for (int b = 0; b < 6; b++) {
            double s = 0; for (int k = 0; k < 6; k++) s += C[a * 6 + k] * Mi[k * 6 + b]; T[a * 6 + b] = s; }
        for (int a = 0; a < 6; a++) for (int b = 0; b < 6; b++) {
            double s = 0; for (int k = 0; k < 6; k++) s += Mi[a * 6 + k] * T[k * 6 + b]; Q[a * 6 + b] = s; }
    } else {
        double f = zeta / (2 * Nn);
        memset(Q, 0, sizeof Q);
        for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) Q[a * 6 + b] = (a != b) * f;
        for (int a = 3; a < 6; a++) Q[a * 6 + a] = -f;
    }
    for (int a = 0, p = 0; a < 6; a++) for (int b = a; b < 6; b++) Qp[p++] = 0.5 * (Q[a * 6 + b] + Q[b * 6 + a]);
}

static inline void qmul(const double *Qp, const double *S, double *q) {
    static const int ix[6][6] = {{0, 1, 2, 3, 4, 5}, {1, 6, 7, 8, 9, 10}, {2, 7, 11, 12, 13, 14},
                                 {3, 8, 12, 15, 16, 17}, {4, 9, 13, 16, 18, 19}, {5, 10, 14, 17, 19, 20}};
    for (int a = 0; a < 6; a++) { double s = 0; for (int b = 0; b < 6; b++) s += Qp[ix[a][b]] * S[b]; q[a] = s; }
}

#define FOR_BONDS(i)                                                                     \
    for (int w_ = 0; w_ < W; w_++)                                                       \
        for (uint64_t bits_ = mask[(i) * W + w_]; bits_; bits_ &= bits_ - 1)

static void accel(const double *U, double *A, int brk) {
    const double s0b = brk ? s0 : INFINITY;
    if (model < 2) {
#pragma omp parallel for schedule(dynamic, 512)
        for (int64_t i = 0; i < N; i++) {
            if (!keep[i]) continue;
            double S[6] = {0};
            const double *ui = U + 3 * i;
            FOR_BONDS(i) {
                int k = w_ * 64 + __builtin_ctzll(bits_);
                const double *uj = U + 3 * (i + dI[k]), r = rk[k];
                double d0 = ox[k] * dx + (uj[0] - ui[0]), d1 = oy[k] * dx + (uj[1] - ui[1]), d2 = oz[k] * dx + (uj[2] - ui[2]);
                double s = (sqrt(d0 * d0 + d1 * d1 + d2 * d2) - r) / r;
                if (s > s0b) { mask[i * W + w_] &= ~(1ull << (k & 63)); continue; }
                double ws = cbk[k] * r * V * s;
                const double *ph = phik + 6 * k;
                for (int a = 0; a < 6; a++) S[a] += ws * ph[a];
            }
            qmul(Qtab + 21 * (int64_t)qidx[i], S, qv + 6 * i);
        }
#pragma omp parallel for schedule(dynamic, 512)
        for (int64_t i = 0; i < N; i++) {
            double ax = 0, ay = 0, az = 0;
            if (keep[i]) {
                const double *ui = U + 3 * i, *qi = qv + 6 * i;
                FOR_BONDS(i) {
                    int k = w_ * 64 + __builtin_ctzll(bits_);
                    int64_t j = i + dI[k];
                    const double *uj = U + 3 * j, *qj = qv + 6 * j, *ph = phik + 6 * k, r = rk[k];
                    double d0 = ox[k] * dx + (uj[0] - ui[0]), d1 = oy[k] * dx + (uj[1] - ui[1]), d2 = oz[k] * dx + (uj[2] - ui[2]);
                    double l = sqrt(d0 * d0 + d1 * d1 + d2 * d2), s = (l - r) / r, c = 0;
                    for (int a = 0; a < 6; a++) c += ph[a] * (qi[a] + qj[a]);
                    double F = cbk[k] * (s + c) / l;
                    ax += F * d0; ay += F * d1; az += F * d2;
                }
            }
            A[3 * i] = kk * ax; A[3 * i + 1] = kk * ay; A[3 * i + 2] = kk * az;
        }
    } else {
#pragma omp parallel for schedule(dynamic, 512)
        for (int64_t i = 0; i < N; i++) {
            if (!keep[i]) continue;
            double t = 0;
            const double *ui = U + 3 * i;
            FOR_BONDS(i) {
                int k = w_ * 64 + __builtin_ctzll(bits_);
                const double *uj = U + 3 * (i + dI[k]), r = rk[k];
                double d0 = ox[k] * dx + (uj[0] - ui[0]), d1 = oy[k] * dx + (uj[1] - ui[1]), d2 = oz[k] * dx + (uj[2] - ui[2]);
                double e = sqrt(d0 * d0 + d1 * d1 + d2 * d2) - r;
                if (e / r > s0b) { mask[i * W + w_] &= ~(1ull << (k & 63)); continue; }
                t += cbk[k] * r * e * V;
            }
            th[i] = 3.0 / mnode[i] * t;
        }
        const double a15 = 15.0;
#pragma omp parallel for schedule(dynamic, 512)
        for (int64_t i = 0; i < N; i++) {
            double ax = 0, ay = 0, az = 0;
            if (keep[i]) {
                const double *ui = U + 3 * i, thi = th[i], mi = mnode[i];
                FOR_BONDS(i) {
                    int k = w_ * 64 + __builtin_ctzll(bits_);
                    int64_t j = i + dI[k];
                    const double *uj = U + 3 * j, r = rk[k], thj = th[j], mj = mnode[j];
                    double d0 = ox[k] * dx + (uj[0] - ui[0]), d1 = oy[k] * dx + (uj[1] - ui[1]), d2 = oz[k] * dx + (uj[2] - ui[2]);
                    double l = sqrt(d0 * d0 + d1 * d1 + d2 * d2), e = l - r;
                    double ti = (3 * Kb * thi / mi) * r + (a15 * Gb / mi) * (e - thi * r / 3);
                    double tj = (3 * Kb * thj / mj) * r + (a15 * Gb / mj) * (e - thj * r / 3);
                    double F = cbk[k] * (ti + tj) / l;
                    ax += F * d0; ay += F * d1; az += F * d2;
                }
            }
            A[3 * i] = kk * ax; A[3 * i + 1] = kk * ay; A[3 * i + 2] = kk * az;
        }
    }
}

static int64_t alive_count(void) {
    int64_t c = 0;
#pragma omp parallel for reduction(+ : c)
    for (int64_t i = 0; i < N * W; i++) c += __builtin_popcountll(mask[i]);
    return c;
}

static void damage(float *D, const int64_t *list, int64_t n) {
#pragma omp parallel for
    for (int64_t p = 0; p < n; p++) {
        int64_t i = list[p];
        double s = 0;
        FOR_BONDS(i) s += cbk[w_ * 64 + __builtin_ctzll(bits_)];
        D[p] = (float)(1.0 - s / den[i]);
    }
}

int main(int argc, char **argv) {
    if (argc < 15) { fprintf(stderr, "usage: see header\n"); return 1; }
    model = atoi(argv[1]); m_ = atof(argv[2]); dx = atof(argv[3]) * 1e-3;
    double thick = atof(argv[4]) * 1e-3, T = atof(argv[5]);
    c0 = atof(argv[6]); zeta = atof(argv[7]); s0 = atof(argv[8]); lam = atof(argv[9]); muL = atof(argv[10]);
    Kb = atof(argv[11]); Gb = atof(argv[12]);
    double dt = atof(argv[13]);
    const char *out = argv[14];
    int check = argc > 15 && !strcmp(argv[15], "check");
    double t0 = omp_get_wtime();
    V = dx * dx * dx; kk = V / rho;
    nx = (int)lround(0.1 / dx); ny = (int)lround(0.2 / dx); nz = (int)lround(thick / dx); if (nz < 1) nz = 1;
    N = (int64_t)nx * ny * nz;

    /* family offsets (dyn3d.family_offsets, pv); TC with the parabolic profile drops g = 0 bonds */
    int R = (int)ceil(m_ + 0.5), cap = (2 * R + 1) * (2 * R + 1) * (2 * R + 1);
    ox = xalloc(cap * sizeof(int)); oy = xalloc(cap * sizeof(int)); oz = xalloc(cap * sizeof(int));
    half = xalloc(cap * sizeof(int)); dI = xalloc(cap * sizeof(int64_t));
    rk = xalloc(cap * sizeof(double)); cbk = xalloc(cap * sizeof(double)); phik = xalloc(6 * cap * sizeof(double));
    K = 0;
    for (int a = -R; a <= R; a++) for (int b = -R; b <= R; b++) for (int c = -R; c <= R; c++) {
        double rn = sqrt((double)(a * a + b * b + c * c));
        if (rn == 0 || rn > m_ + 0.5) continue;
        double beta = (double)(float)(rn <= m_ - 0.5 ? 1.0 : m_ + 0.5 - rn);   /* float32 as make_bonds */
        double w;
        if (model == 2) w = beta;
        else {
            double g = 1.0;
            if (model == 1) { double qq = rn / m_; g = 1 - qq * qq; if (g <= 0) continue; }
            w = c0 * beta * g;
        }
        ox[K] = a; oy[K] = b; oz[K] = c; rk[K] = rn * dx; cbk[K] = w;
        half[K] = a > 0 || (a == 0 && (b > 0 || (b == 0 && c > 0)));
        dI[K] = ((int64_t)a * ny + b) * nz + c;
        double n0 = a / rn, n1 = b / rn, n2 = c / rn, *ph = phik + 6 * K;
        ph[0] = n0 * n0; ph[1] = n1 * n1; ph[2] = n2 * n2; ph[3] = SQ2 * n1 * n2; ph[4] = SQ2 * n0 * n2; ph[5] = SQ2 * n0 * n1;
        K++;
    }
    W = (K + 63) / 64;

    keep = xalloc(N); mask = xalloc(N * W * sizeof(uint64_t)); den = xalloc(N * sizeof(double));
    qidx = xalloc(N * sizeof(int32_t));
    int64_t nkeep = 0;
    for (int64_t i = 0; i < N; i++) {
        double x[3]; node_xyz(i, x);
        keep[i] = !(x[0] < 0.05 && fabs(fabs(x[1]) - 0.025) < 1.5e-3 / 2 + 1e-12);
        nkeep += keep[i];
    }
    /* bonds, pre-cuts, node sums; Q per node only where the family is not the full bulk family */
    double *Mb = xalloc(36 * sizeof(double)), Nb = 0;
    for (int k = 0; k < K; k++) {
        double wr = cbk[k] * rk[k] * V;
        for (int a = 0; a < 6; a++) for (int b = 0; b < 6; b++) Mb[a * 6 + b] += wr * phik[6 * k + a] * phik[6 * k + b];
        Nb += 2.0 / 3.0 * wr;
    }
    uint8_t *full = xalloc(N);
    int64_t nexist = 0, ncut = 0;
    if (model == 2) mnode = xalloc(N * sizeof(double));
#pragma omp parallel for schedule(dynamic, 256) reduction(+ : nexist, ncut)
    for (int64_t i = 0; i < N; i++) {
        if (!keep[i]) continue;
        int64_t iz = i % nz, iy = (i / nz) % ny, ix = i / ((int64_t)ny * nz);
        double xi[3]; node_xyz(i, xi);
        int all = 1; double dsum = 0, msum = 0;
        for (int k = 0; k < K; k++) {
            int64_t jx = ix + ox[k], jy = iy + oy[k], jz = iz + oz[k];
            if (jx < 0 || jx >= nx || jy < 0 || jy >= ny || jz < 0 || jz >= nz) { all = 0; continue; }
            int64_t j = i + dI[k];
            if (!keep[j]) { all = 0; dsum += cbk[k]; continue; }   /* notch node: bond counts as broken in the damage */
            double xj[3]; node_xyz(j, xj);
            int cut = half[k] ? is_cut(xi, xj) : is_cut(xj, xi);
            nexist++; ncut += cut;
            if (cut && half[k] && getenv("KWDBG"))
#pragma omp critical
                printf("CUT %.17g %.17g %.17g %.17g %.17g %.17g\n", xi[0], xi[1], xi[2], xj[0], xj[1], xj[2]);
            if (!cut) mask[i * W + k / 64] |= 1ull << (k & 63);
            dsum += cbk[k];
            msum += cbk[k] * rk[k] * rk[k] * V;
        }
        den[i] = dsum; full[i] = all;
        if (model == 2) mnode[i] = msum;
    }
    int64_t nsurf = 0;
    for (int64_t i = 0; i < N; i++) qidx[i] = (keep[i] && !full[i]) ? (int32_t)(++nsurf) : 0;
    if (model < 2) {
        Qtab = xalloc((nsurf + 1) * 21 * sizeof(double));
        qv = xalloc(N * 6 * sizeof(double));
        make_Q(Mb, Nb, Qtab);
#pragma omp parallel for schedule(dynamic, 256)
        for (int64_t i = 0; i < N; i++) {
            if (!qidx[i]) continue;
            int64_t iz = i % nz, iy = (i / nz) % ny, ix = i / ((int64_t)ny * nz);
            double M[36] = {0}, Nn = 0;
            for (int k = 0; k < K; k++) {
                int64_t jx = ix + ox[k], jy = iy + oy[k], jz = iz + oz[k];
                if (jx < 0 || jx >= nx || jy < 0 || jy >= ny || jz < 0 || jz >= nz || !keep[i + dI[k]]) continue;
                double wr = cbk[k] * rk[k] * V;
                for (int a = 0; a < 6; a++) for (int b = 0; b < 6; b++) M[a * 6 + b] += wr * phik[6 * k + a] * phik[6 * k + b];
                Nn += 2.0 / 3.0 * wr;
            }
            make_Q(M, Nn, Qtab + 21 * (int64_t)qidx[i]);
        }
    } else th = xalloc(N * sizeof(double));
    free(full);
    int64_t *list = xalloc(nkeep * sizeof(int64_t));
    for (int64_t i = 0, p = 0; i < N; i++) if (keep[i]) list[p++] = i;
    double *u = xalloc(3 * N * sizeof(double)), *v = xalloc(3 * N * sizeof(double)), *a = xalloc(3 * N * sizeof(double));
    printf("model %d m %g dx %g mm nz %d: nodes %lld, bonds %lld (pre-cut %lld), offsets %d, surface-Q nodes %lld, threads %d, "
           "setup %.1f s\n", model, m_, dx * 1e3, nz, (long long)nkeep, (long long)(nexist / 2), (long long)(ncut / 2), K,
           (long long)nsurf, omp_get_max_threads(), omp_get_wtime() - t0);
    fflush(stdout);

    if (check) {
        FILE *f = fopen(argv[16], "rb");
        double *buf = xalloc(3 * nkeep * sizeof(double));
        if (fread(buf, sizeof(double), 3 * nkeep, f) != (size_t)(3 * nkeep)) { fprintf(stderr, "short u file\n"); return 1; }
        fclose(f);
        for (int64_t p = 0; p < nkeep; p++) memcpy(u + 3 * list[p], buf + 3 * p, 3 * sizeof(double));
        accel(u, a, 0);
        for (int64_t p = 0; p < nkeep; p++) memcpy(buf + 3 * p, a + 3 * list[p], 3 * sizeof(double));
        f = fopen(argv[17], "wb"); fwrite(buf, sizeof(double), 3 * nkeep, f); fclose(f);
        printf("check written\n");
        return 0;
    }

    if (dt <= 0) {                                         /* dyn3d.omega_max: power iteration, 60 iterations */
        double eps = 1e-9 * dx, lamv = 0;
        uint64_t st = 88172645463325252ull;
        for (int64_t i = 0; i < 3 * N; i++) {
            double u1, u2;
            st ^= st << 13; st ^= st >> 7; st ^= st << 17; u1 = ((st >> 11) + 0.5) / 9007199254740992.0;
            st ^= st << 13; st ^= st >> 7; st ^= st << 17; u2 = ((st >> 11) + 0.5) / 9007199254740992.0;
            v[i] = keep[i / 3] ? sqrt(-2 * log(u1)) * cos(6.283185307179586 * u2) : 0.0;
        }
        for (int it = 0; it < 60; it++) {
            double nrm = 0;
            for (int64_t i = 0; i < 3 * N; i++) nrm += v[i] * v[i];
            nrm = sqrt(nrm);
            for (int64_t i = 0; i < 3 * N; i++) u[i] = eps * v[i] / nrm;
            accel(u, a, 0);
            lamv = 0;
            for (int64_t i = 0; i < 3 * N; i++) { double wv = -a[i] / eps; lamv += v[i] / nrm * wv; v[i] = wv; }
        }
        dt = 0.41 * 2.0 / sqrt(fabs(lamv));
        memset(u, 0, 3 * N * sizeof(double)); memset(v, 0, 3 * N * sizeof(double));
        printf("power iteration: omega_max %.6e, dt %.6e (%.1f s)\n", sqrt(fabs(lamv)), dt, omp_get_wtime() - t0);
    }
    /* impact nodes and integration (dyn3d.integrate) */
    const double v0 = 16.5;
    int64_t nimp = 0, *imp = xalloc(nkeep * sizeof(int64_t));
    for (int64_t p = 0; p < nkeep; p++) {
        double x[3]; node_xyz(list[p], x);
        if (x[0] < 3 * dx && fabs(x[1]) < 0.025 - 1.5e-3 / 2) imp[nimp++] = list[p];
    }
    int64_t nsteps = (int64_t)ceil(T / dt), ss[3] = {llround(30e-6 / dt), llround(60e-6 / dt), nsteps};
    int nsnap = 3;
    float *D = xalloc((size_t)nsnap * nkeep * sizeof(float));
    double st_[3];
    int64_t alive0 = alive_count();
    for (int64_t p = 0; p < nimp; p++) v[3 * imp[p]] = v0;
    accel(u, a, 1);
    double tl = omp_get_wtime();
    int snap = 0;
    for (int64_t step = 1; step <= nsteps; step++) {
        for (int64_t i = 0; i < 3 * N; i++) v[i] += 0.5 * dt * a[i];
        for (int64_t p = 0; p < nimp; p++) v[3 * imp[p]] = v0;
        for (int64_t i = 0; i < 3 * N; i++) u[i] += dt * v[i];
        accel(u, a, 1);
        for (int64_t i = 0; i < 3 * N; i++) v[i] += 0.5 * dt * a[i];
        for (int64_t p = 0; p < nimp; p++) v[3 * imp[p]] = v0;
        if (snap < nsnap && step == ss[snap]) {
            damage(D + (size_t)snap * nkeep, list, nkeep); st_[snap] = step * dt; snap++;
            if (snap < nsnap && ss[snap] == step) { memcpy(D + (size_t)snap * nkeep, D + (size_t)(snap - 1) * nkeep, nkeep * 4); st_[snap] = step * dt; snap++; }
        }
        if (step % 200 == 0 || step == nsteps) {
            printf("  step %lld/%lld  t=%.1f us  broken=%lld  wall=%.0fs\n", (long long)step, (long long)nsteps, step * dt * 1e6,
                   (long long)((alive0 - alive_count()) / 2), omp_get_wtime() - tl);
            fflush(stdout);
        }
    }
    FILE *f = fopen(out, "wb");
    int32_t ns = nsnap; int64_t broken = (alive0 - alive_count()) / 2;
    fwrite(&nkeep, 8, 1, f); fwrite(&ns, 4, 1, f); fwrite(st_, 8, nsnap, f); fwrite(&dt, 8, 1, f);
    float *buf = xalloc(3 * nkeep * sizeof(float));
    for (int64_t p = 0; p < nkeep; p++) { double x[3]; node_xyz(list[p], x); for (int c = 0; c < 3; c++) buf[3 * p + c] = (float)x[c]; }
    fwrite(buf, 4, 3 * nkeep, f);
    for (int64_t p = 0; p < nkeep; p++) for (int c = 0; c < 3; c++) buf[3 * p + c] = (float)u[3 * list[p] + c];
    fwrite(buf, 4, 3 * nkeep, f);
    fwrite(D, 4, (size_t)nsnap * nkeep, f);
    fwrite(&broken, 8, 1, f);
    fclose(f);
    printf("wrote %s, total %.0f s\n", out, omp_get_wtime() - t0);
    return 0;
}
