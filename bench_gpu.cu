/* Phase 5 step 2: GPU cost of one internal-force evaluation, BB-PD, OSB-PD (LPS) and TC-BBPD (folded q form),
 * same lattice, constants and displacement field as bench_cost.c.
 * Layout: ELL (neighbour slot k of node i at k*n + i, padded with -1), so a warp reads 32 consecutive nodes'
 * k-th bonds coalesced; one thread per node, pull form (no atomics), two passes for OSB and TC as on the CPU.
 * Per bond only the neighbour index is stored (4 bytes): r0 and n(x)n are recomputed from X (lattice offsets are
 * small integers, exact in float), so TC's extra work is arithmetic only.
 * Stretch numerator l - r0 = (2 d.eta + eta.eta) / (l + r0) (no cancellation; needed in float).
 * Real = float and double; forces checked against a host double reference (same formula as bench_cost.c).
 * q layout: per node contiguous (default, ~5% faster in 3D) or -DQSOA component-major.
 * Windows: build_gpu.bat (MSVC 14.52 needs -allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH with CUDA 13.3).
 * Build: nvcc -O3 -arch=sm_86 -DD=3 bench_gpu.cu -o benchgpu3     Run: benchgpu3 <nodes per side> <m> <reps>
 */
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <array>
#include <cuda_runtime.h>

#ifndef D
#define D 2
#endif
#define NS (D * (D + 1) / 2)
#ifndef QSOA                                /* q per node contiguous (one cache line per neighbour gather) */
#define QIX(i, q) ((size_t)(i) * NS + (q))
#else                                        /* q component-major (SoA) */
#define QIX(i, q) ((size_t)(q) * g.n + (i))
#endif
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

#define KB 1.0
#define GB 0.6
#define ZETA 0.2

template <typename T> struct Dev {
    int n, K; const int *nbr; const T *X, *u; T *f, *A, *B, *Q, *mw, *Ninv;
    unsigned char *act, *hot; T s_act;            /* adaptive coupling (phase 5 step 3) */
};

template <typename T> __device__ __forceinline__ void bond(const Dev<T> &g, int i, int j, T d[3], T e[3], T &r, T &l, T &ext) {
    T dd = 0, de = 0, ee = 0;
    for (int k = 0; k < D; k++) {
        d[k] = g.X[j * D + k] - g.X[i * D + k];
        T et = g.u[j * D + k] - g.u[i * D + k];
        e[k] = d[k] + et; dd += d[k] * d[k]; de += d[k] * et; ee += et * et;
    }
    r = sqrt(dd); l = sqrt(dd + 2 * de + ee); ext = (2 * de + ee) / (l + r);      /* = l - r */
}

template <typename T> __global__ void k_bb(Dev<T> g) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= g.n) return;
    T fi[3] = {0, 0, 0};
    for (int k = 0; k < g.K; k++) { int j = g.nbr[(size_t)k * g.n + i]; if (j < 0) continue;
        T d[3], e[3], r, l, ext; bond(g, i, j, d, e, r, l, ext); T F = ext / (r * l);
        for (int c = 0; c < D; c++) fi[c] += F * e[c]; }
    for (int c = 0; c < D; c++) g.f[i * D + c] = fi[c];
}

template <typename T> __global__ void k_osb1(Dev<T> g) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= g.n) return;
    T t = 0;
    for (int k = 0; k < g.K; k++) { int j = g.nbr[(size_t)k * g.n + i]; if (j < 0) continue;
        T d[3], e[3], r, l, ext; bond(g, i, j, d, e, r, l, ext); t += r * ext; }
    T mw = g.mw[i], th = 3 * t / mw;
    g.A[i] = th * T(3 * KB - 5 * GB) / mw; g.B[i] = T(15 * GB) / mw;
}

template <typename T> __global__ void k_osb2(Dev<T> g) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= g.n) return;
    T fi[3] = {0, 0, 0}, Ai = g.A[i], Bi = g.B[i];
    for (int k = 0; k < g.K; k++) { int j = g.nbr[(size_t)k * g.n + i]; if (j < 0) continue;
        T d[3], e[3], r, l, ext; bond(g, i, j, d, e, r, l, ext);
        T F = (r * (Ai + g.A[j]) + ext * (Bi + g.B[j])) / l;
        for (int c = 0; c < D; c++) fi[c] += F * e[c]; }
    for (int c = 0; c < D; c++) g.f[i * D + c] = fi[c];
}

template <typename T> __global__ void k_tc1(Dev<T> g) {                 /* S_i -> folded q_i */
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= g.n) return;
    T S[NS]; for (int q = 0; q < NS; q++) S[q] = 0;
    for (int k = 0; k < g.K; k++) { int j = g.nbr[(size_t)k * g.n + i]; if (j < 0) continue;
        T d[3], e[3], r, l, ext; bond(g, i, j, d, e, r, l, ext); T w = ext / (r * r); int q = 0;
        for (int a = 0; a < D; a++) for (int b = a; b < D; b++, q++) S[q] += w * d[a] * d[b]; }
    T al = T(0.5 * ZETA) * g.Ninv[i], tr = 0; int q = 0;
    for (int a = 0; a < D; a++) for (int b = a; b < D; b++, q++) if (a == b) tr += S[q];
    q = 0; for (int a = 0; a < D; a++) for (int b = a; b < D; b++, q++)
        g.Q[QIX(i, q)] = (a == b) ? al * (tr - S[q]) : -2 * al * S[q];   /* off-diagonals x2 folded in */
}

template <typename T> __global__ void k_tc2(Dev<T> g) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= g.n) return;
    T fi[3] = {0, 0, 0}, Qi[NS];
    for (int q = 0; q < NS; q++) Qi[q] = g.Q[QIX(i, q)];
    for (int k = 0; k < g.K; k++) { int j = g.nbr[(size_t)k * g.n + i]; if (j < 0) continue;
        T d[3], e[3], r, l, ext; bond(g, i, j, d, e, r, l, ext); T c = 0; int q = 0;
        for (int a = 0; a < D; a++) for (int b = a; b < D; b++, q++) c += (Qi[q] + g.Q[QIX(j, q)]) * d[a] * d[b];
        T F = (ext / r + c / (r * r)) / l;
        for (int cc = 0; cc < D; cc++) fi[cc] += F * e[cc]; }
    for (int c = 0; c < D; c++) g.f[i * D + c] = fi[c];
}

/* Adaptive coupling: pass 1 only at active nodes (q = 0 elsewhere); pass 2 adds the contraction only on bonds with
 * an active end, and flags inactive nodes that have a bond with |s| > s_act (activated for the next step). */
template <typename T> __global__ void k_tca1(Dev<T> g) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= g.n) return;
    if (!g.act[i]) { for (int q = 0; q < NS; q++) g.Q[QIX(i, q)] = 0; return; }
    T S[NS]; for (int q = 0; q < NS; q++) S[q] = 0;
    for (int k = 0; k < g.K; k++) { int j = g.nbr[(size_t)k * g.n + i]; if (j < 0) continue;
        T d[3], e[3], r, l, ext; bond(g, i, j, d, e, r, l, ext); T w = ext / (r * r); int q = 0;
        for (int a = 0; a < D; a++) for (int b = a; b < D; b++, q++) S[q] += w * d[a] * d[b]; }
    T al = T(0.5 * ZETA) * g.Ninv[i], tr = 0; int q = 0;
    for (int a = 0; a < D; a++) for (int b = a; b < D; b++, q++) if (a == b) tr += S[q];
    q = 0; for (int a = 0; a < D; a++) for (int b = a; b < D; b++, q++)
        g.Q[QIX(i, q)] = (a == b) ? al * (tr - S[q]) : -2 * al * S[q];
}

template <typename T> __global__ void k_tca2(Dev<T> g) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= g.n) return;
    T fi[3] = {0, 0, 0}, Qi[NS]; int ai = g.act[i], hot = 0;
    for (int q = 0; q < NS; q++) Qi[q] = ai ? g.Q[QIX(i, q)] : T(0);
    for (int k = 0; k < g.K; k++) { int j = g.nbr[(size_t)k * g.n + i]; if (j < 0) continue;
        T d[3], e[3], r, l, ext; bond(g, i, j, d, e, r, l, ext); T F = ext / r;
        if (ai | g.act[j]) { T c = 0; int q = 0;
            for (int a = 0; a < D; a++) for (int b = a; b < D; b++, q++) c += (Qi[q] + g.Q[QIX(j, q)]) * d[a] * d[b];
            F += c / (r * r); }
        else hot |= fabs(ext) > g.s_act * r;
        F /= l;
        for (int cc = 0; cc < D; cc++) fi[cc] += F * e[cc]; }
    for (int c = 0; c < D; c++) g.f[i * D + c] = fi[c];
    if (hot) g.hot[i] = 1;
}

/* ---------------- host: lattice, reference ---------------- */
static int n, K;
static std::vector<int> nbr;               /* ELL */
static std::vector<double> X, U, MW, NINV;

static void build(int L, int m) {
    n = 1; for (int k = 0; k < D; k++) n *= L;
    std::vector<std::array<int, 3>> offs;
    for (int a = -m; a <= m; a++) for (int b = -m; b <= m; b++) for (int c = (D == 3 ? -m : 0); c <= (D == 3 ? m : 0); c++) {
        int r2 = a * a + b * b + c * c; if (r2 == 0 || r2 > m * m) continue; offs.push_back({a, b, c}); }
    K = (int)offs.size();
    X.resize((size_t)n * D); U.resize((size_t)n * D); MW.assign(n, 0); NINV.assign(n, 0);
    nbr.assign((size_t)K * n, -1);
    for (int i = 0; i < n; i++) {
        int x[3] = {0, 0, 0}, t = i; for (int k = 0; k < D; k++) { x[k] = t % L; t /= L; X[i * D + k] = x[k]; }
        double Ni = 0;
        for (int o = 0; o < K; o++) { int y, ok = 1, j = 0, mul = 1;
            for (int k = 0; k < D; k++) { y = x[k] + offs[o][k]; if (y < 0 || y >= L) ok = 0; j += y * mul; mul *= L; }
            if (!ok) continue;
            nbr[(size_t)o * n + i] = j;
            double r2 = 0; for (int k = 0; k < D; k++) r2 += offs[o][k] * offs[o][k];
            MW[i] += r2; Ni += 0.5 * sqrt(r2); }
        NINV[i] = 1 / Ni;
    }
    srand(1); for (int i = 0; i < n * D; i++) U[i] = 1e-3 * (rand() / (double)RAND_MAX - 0.5);
}

/* host double reference, plain l - r0 as in bench_cost.c (tc_q) */
static void ref(int which, std::vector<double> &F) {
    F.assign((size_t)n * D, 0);
    std::vector<double> A(n), B(n), Q((size_t)n * NS);
    auto geo = [&](int i, int j, double *d, double *e, double &r, double &l) {
        r = 0; l = 0; for (int k = 0; k < D; k++) { d[k] = X[j * D + k] - X[i * D + k]; e[k] = d[k] + U[j * D + k] - U[i * D + k];
            r += d[k] * d[k]; l += e[k] * e[k]; } r = sqrt(r); l = sqrt(l); };
    if (which == 1) for (int i = 0; i < n; i++) { double t = 0;
        for (int k = 0; k < K; k++) { int j = nbr[(size_t)k * n + i]; if (j < 0) continue; double d[3], e[3], r, l; geo(i, j, d, e, r, l); t += r * (l - r); }
        double th = 3 * t / MW[i]; A[i] = th * (3 * KB - 5 * GB) / MW[i]; B[i] = 15 * GB / MW[i]; }
    if (which == 2) for (int i = 0; i < n; i++) { double S[NS] = {0}, tr = 0;
        for (int k = 0; k < K; k++) { int j = nbr[(size_t)k * n + i]; if (j < 0) continue; double d[3], e[3], r, l; geo(i, j, d, e, r, l);
            int q = 0; for (int a = 0; a < D; a++) for (int b = a; b < D; b++, q++) S[q] += (l - r) * d[a] * d[b] / (r * r); }
        double al = 0.5 * ZETA * NINV[i]; int q = 0;
        for (int a = 0; a < D; a++) for (int b = a; b < D; b++, q++) if (a == b) tr += S[q];
        q = 0; for (int a = 0; a < D; a++) for (int b = a; b < D; b++, q++) Q[(size_t)i * NS + q] = (a == b) ? al * (tr - S[q]) : -2 * al * S[q]; }
    for (int i = 0; i < n; i++) for (int k = 0; k < K; k++) { int j = nbr[(size_t)k * n + i]; if (j < 0) continue;
        double d[3], e[3], r, l, Fb; geo(i, j, d, e, r, l);
        if (which == 0) Fb = (l - r) / (r * l);
        else if (which == 1) Fb = (r * (A[i] + A[j]) + (l - r) * (B[i] + B[j])) / l;
        else { double c = 0; int q = 0; for (int a = 0; a < D; a++) for (int b = a; b < D; b++, q++)
                   c += (Q[(size_t)i * NS + q] + Q[(size_t)j * NS + q]) * d[a] * d[b];
               Fb = ((l - r) / r + c / (r * r)) / l; }
        for (int c = 0; c < D; c++) F[i * D + c] += Fb * e[c]; }
}

template <typename T> static void run(int reps, const std::vector<double> *R, const char *name) {
    Dev<T> g; g.n = n; g.K = K;
    std::vector<T> hX(X.begin(), X.end()), hu(U.begin(), U.end()), hmw(MW.begin(), MW.end()), hN(NINV.begin(), NINV.end());
    int *dn; T *dX, *du, *df, *dA, *dB, *dQ, *dmw, *dN;
    CK(cudaMalloc(&dn, sizeof(int) * nbr.size())); CK(cudaMemcpy(dn, nbr.data(), sizeof(int) * nbr.size(), cudaMemcpyHostToDevice));
    size_t nd = (size_t)n * D;
    CK(cudaMalloc(&dX, sizeof(T) * nd)); CK(cudaMalloc(&du, sizeof(T) * nd)); CK(cudaMalloc(&df, sizeof(T) * nd));
    CK(cudaMalloc(&dA, sizeof(T) * n)); CK(cudaMalloc(&dB, sizeof(T) * n)); CK(cudaMalloc(&dQ, sizeof(T) * n * NS));
    CK(cudaMalloc(&dmw, sizeof(T) * n)); CK(cudaMalloc(&dN, sizeof(T) * n));
    CK(cudaMemcpy(dX, hX.data(), sizeof(T) * nd, cudaMemcpyHostToDevice)); CK(cudaMemcpy(du, hu.data(), sizeof(T) * nd, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dmw, hmw.data(), sizeof(T) * n, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dN, hN.data(), sizeof(T) * n, cudaMemcpyHostToDevice));
    g.nbr = dn; g.X = dX; g.u = du; g.f = df; g.A = dA; g.B = dB; g.Q = dQ; g.mw = dmw; g.Ninv = dN;
    int bs = 128, nbk = (n + bs - 1) / bs;
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    double t[3], err[3];
    std::vector<T> hf(nd);
    for (int w = 0; w < 3; w++) {
        auto launch = [&]() {
            if (w == 0) k_bb<T><<<nbk, bs>>>(g);
            else if (w == 1) { k_osb1<T><<<nbk, bs>>>(g); k_osb2<T><<<nbk, bs>>>(g); }
            else { k_tc1<T><<<nbk, bs>>>(g); k_tc2<T><<<nbk, bs>>>(g); } };
        launch(); CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(hf.data(), df, sizeof(T) * nd, cudaMemcpyDeviceToHost));
        double d = 0, mg = 0; for (size_t q = 0; q < nd; q++) { d = std::max(d, fabs((double)hf[q] - R[w][q])); mg = std::max(mg, fabs(R[w][q])); }
        err[w] = d / mg;
        float best = 1e30f;
        for (int r = 0; r < reps; r++) { cudaEventRecord(e0); launch(); cudaEventRecord(e1); cudaEventSynchronize(e1);
            float ms; cudaEventElapsedTime(&ms, e0, e1); best = std::min(best, ms); }
        t[w] = best;
    }
    printf("   GPU %-6s: BB %7.2f  OSB %7.2f  TC %7.2f ms | OSB/BB %.2f  TC/BB %.2f  TC/OSB %.2f | "
           "bonds/s (TC) %.2e | check vs host double %.1e %.1e %.1e\n", name, t[0], t[1], t[2], t[1] / t[0], t[2] / t[0], t[2] / t[1],
           (double)K * n / (t[2] * 1e-3), err[0], err[1], err[2]);
    /* adaptive TC: active = nodes in the first fraction of the slowest index (a contiguous region, as behind a
     * wave front); s_act = huge so the flags do not change during the timing.  Check at fraction 1 vs full TC. */
    unsigned char *dact, *dhot; CK(cudaMalloc(&dact, n)); CK(cudaMalloc(&dhot, n)); CK(cudaMemset(dhot, 0, n));
    g.act = dact; g.hot = dhot; g.s_act = T(1e30);
    printf("   GPU %-6s adaptive TC, ms (TC-BB share) by active fraction:", name);
    for (double fa : {0.0, 0.25, 0.5, 0.75, 1.0}) {
        std::vector<unsigned char> ha(n); int na = (int)(fa * n); for (int i = 0; i < n; i++) ha[i] = i < na;
        CK(cudaMemcpy(dact, ha.data(), n, cudaMemcpyHostToDevice));
        k_tca1<T><<<nbk, bs>>>(g); k_tca2<T><<<nbk, bs>>>(g); CK(cudaDeviceSynchronize());
        if (fa == 1.0) { CK(cudaMemcpy(hf.data(), df, sizeof(T) * nd, cudaMemcpyDeviceToHost));
            double d = 0, mg = 0; for (size_t q = 0; q < nd; q++) { d = std::max(d, fabs((double)hf[q] - R[2][q])); mg = std::max(mg, fabs(R[2][q])); }
            err[2] = d / mg; }
        float best = 1e30f;
        for (int r = 0; r < reps; r++) { cudaEventRecord(e0); k_tca1<T><<<nbk, bs>>>(g); k_tca2<T><<<nbk, bs>>>(g);
            cudaEventRecord(e1); cudaEventSynchronize(e1); float ms; cudaEventElapsedTime(&ms, e0, e1); best = std::min(best, ms); }
        printf("  %.2f: %.2f (%.2f)", fa, best, (best - t[0]) / (t[2] - t[0]));
    }
    printf("  | check at 1: %.1e\n", err[2]);
    cudaFree(dact); cudaFree(dhot);
    cudaFree(dn); cudaFree(dX); cudaFree(du); cudaFree(df); cudaFree(dA); cudaFree(dB); cudaFree(dQ); cudaFree(dmw); cudaFree(dN);
}

int main(int argc, char **argv) {
    int L = atoi(argv[1]), m = atoi(argv[2]), reps = argc > 3 ? atoi(argv[3]) : 10;
    build(L, m);
    long nb = 0; for (int v : nbr) nb += v >= 0;
    cudaDeviceProp p; cudaGetDeviceProperties(&p, 0);
    printf("%dD L=%d m=%d nodes=%d bonds=%ld (ELL width %d) on %s\n", D, L, m, n, nb, K, p.name);
    std::vector<double> R[3]; for (int w = 0; w < 3; w++) ref(w, R[w]);
    run<float>(reps, R, "float");
    run<double>(reps, R, "double");
    return 0;
}
