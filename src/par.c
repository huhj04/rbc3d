/* par.c -- parallel layer: theta-slab domain decomposition (each rank owns a
 * block of theta planes, all r and z).  r- and z-operations (including the
 * stacked-cell temperature column and the z eigen-transform) stay local; the
 * pressure solver and the axis filter use global transposes.
 *
 * Three backends, chosen at compile time:
 *   (default)       serial, 1 rank
 *   -DUSE_MPI       real MPI (hybrid MPI + OpenMP on Discovery)
 *   -DUSE_THREADRANKS  P "ranks" emulated by pthreads in one process, used to
 *                   test the decomposition logic where no MPI is installed.
 * Only the functions in this file differ between backends. */
#include "rbc.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef USE_MPI
#include <mpi.h>
#endif
#ifdef USE_THREADRANKS
#include <pthread.h>
static pthread_barrier_t tr_bar;
static pthread_mutex_t tr_mtx = PTHREAD_MUTEX_INITIALIZER;
static int tr_size = 1;
static RBC_TLS int tr_rank = 0;
static const double *tr_sptr[1024]; static const int *tr_scnt[1024], *tr_sdsp[1024];
static double *tr_ptr[1024]; static int tr_nx[1024];
#define BAR() pthread_barrier_wait(&tr_bar)
#endif

static RBC_TLS int p_rank = 0, p_size = 1;

void par_init(int *argc, char ***argv)
{
    (void)argc; (void)argv;
#ifdef USE_MPI
    int prov;
    MPI_Init_thread(argc, argv, MPI_THREAD_FUNNELED, &prov);
    MPI_Comm_rank(MPI_COMM_WORLD, &p_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p_size);
#elif defined(USE_THREADRANKS)
    p_rank = tr_rank; p_size = tr_size;
#endif
}

void par_finalize(void)
{
#ifdef USE_MPI
    MPI_Finalize();
#endif
}

/* OpenMP thread count when OMP_NUM_THREADS is not set.  Without it, OpenMP starts one thread
 * per core it can see (64 or more on a login node), which exceeds the per-user thread limit on
 * Discovery login nodes ("Thread creation failed: Resource temporarily unavailable").
 *   OMP_NUM_THREADS set       -> used as is
 *   inside Slurm with -c N    -> N (SLURM_CPUS_PER_TASK)
 *   otherwise                 -> at most 4
 * Returns 1 if a default was applied (for the log), 0 otherwise. */
int par_default_threads(void)
{
#ifdef _OPENMP
    if (getenv("OMP_NUM_THREADS")) return 0;
    const char *s = getenv("SLURM_CPUS_PER_TASK");
    int n = s ? atoi(s) : 0;
    if (n < 1) { n = omp_get_num_procs(); if (n > 4) n = 4; }
    omp_set_num_threads(n);
    return 1;
#else
    return 0;
#endif
}

int par_rank(void) { return p_rank; }
int par_size(void) { return p_size; }

void par_barrier(void)
{
    if (p_size == 1) return;          /* nothing to wait for (also safe before par_init) */
#ifdef USE_MPI
    MPI_Barrier(MPI_COMM_WORLD);
#elif defined(USE_THREADRANKS)
    BAR();
#endif
}

void par_lock(void)
{
#ifdef USE_THREADRANKS
    pthread_mutex_lock(&tr_mtx);
#endif
}
void par_unlock(void)
{
#ifdef USE_THREADRANKS
    pthread_mutex_unlock(&tr_mtx);
#endif
}

void par_block(int n, int P, int r, int *cnt, int *off)
{
    int b = n / P, e = n % P;
    *cnt = b + (r < e);
    *off = r * b + (r < e ? r : e);
}

static void reduce(double *v, int n, int ismax)
{
    if (p_size == 1) return;
#ifdef USE_MPI
    MPI_Allreduce(MPI_IN_PLACE, v, n, MPI_DOUBLE, ismax ? MPI_MAX : MPI_SUM, MPI_COMM_WORLD);
#elif defined(USE_THREADRANKS)
    tr_ptr[p_rank] = v; BAR();
    double *tmp = malloc(n * sizeof(double));
    for (int q = 0; q < n; q++) {
        double s = ismax ? -1e308 : 0.0;
        for (int r = 0; r < p_size; r++) s = ismax ? fmax(s, tr_ptr[r][q]) : s + tr_ptr[r][q];
        tmp[q] = s;
    }
    BAR();
    memcpy(v, tmp, n * sizeof(double)); free(tmp);
    BAR();
#endif
}
void par_sum(double *v, int n) { reduce(v, n, 0); }
void par_max(double *v, int n) { reduce(v, n, 1); }

void par_bcast(void *buf, size_t bytes)
{
    if (p_size == 1) return;
#ifdef USE_MPI
    MPI_Bcast(buf, (int)bytes, MPI_BYTE, 0, MPI_COMM_WORLD);
#elif defined(USE_THREADRANKS)
    if (p_rank == 0) tr_ptr[0] = buf;
    BAR();
    if (p_rank != 0) memcpy(buf, tr_ptr[0], bytes);
    BAR();
#endif
}

/* counts/displacements in doubles */
void par_alltoallv(const double *sb, const int *sc, const int *sd, double *rb, const int *rc, const int *rd)
{
#ifdef USE_MPI
    static double dummy[2];   /* some MPI libraries reject NULL buffers even with zero counts */
    MPI_Alltoallv(sb ? sb : dummy, sc, sd, MPI_DOUBLE, rb ? rb : dummy, rc, rd, MPI_DOUBLE, MPI_COMM_WORLD);
#elif defined(USE_THREADRANKS)
    tr_sptr[p_rank] = sb; tr_scnt[p_rank] = sc; tr_sdsp[p_rank] = sd;
    BAR();
    for (int p = 0; p < p_size; p++)
        memcpy(rb + rd[p], tr_sptr[p] + tr_sdsp[p][p_rank], sizeof(double) * tr_scnt[p][p_rank]);
    BAR();
    (void)rc;
#else
    memcpy(rb + rd[0], sb + sd[0], sizeof(double) * sc[0]); (void)rc;
#endif
}

/* periodic theta halo: ghost planes i = 0 and i = Ntl+1 (all j, k) */
void halo_theta(const Grid *G, double *a)
{
    int nyz = G->ny * G->nz;
    if (p_size == 1 || G->global) {
#pragma omp parallel for schedule(static)
        for (int q = 0; q < nyz; q++) {
            a[(size_t)q * G->nx] = a[(size_t)q * G->nx + G->Ntl];
            a[(size_t)q * G->nx + G->Ntl + 1] = a[(size_t)q * G->nx + 1];
        }
        return;
    }
#if defined(USE_MPI) || defined(USE_THREADRANKS)
    int left = (p_rank + p_size - 1) % p_size, right = (p_rank + 1) % p_size;
#endif
#ifdef USE_MPI
    double *sl = calloc((size_t)nyz * 4, sizeof(double));   /* zero-filled: no uninitialized send */
    if (!sl) { fprintf(stderr, "halo_theta: out of memory\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
    double *sr = sl + nyz, *rl = sl + 2 * nyz, *rr = sl + 3 * nyz;
    for (int q = 0; q < nyz; q++) { sl[q] = a[(size_t)q * G->nx + 1]; sr[q] = a[(size_t)q * G->nx + G->Ntl]; }
    MPI_Sendrecv(sl, nyz, MPI_DOUBLE, left, 11, rr, nyz, MPI_DOUBLE, right, 11, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Sendrecv(sr, nyz, MPI_DOUBLE, right, 12, rl, nyz, MPI_DOUBLE, left, 12, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    for (int q = 0; q < nyz; q++) { a[(size_t)q * G->nx] = rl[q]; a[(size_t)q * G->nx + G->Ntl + 1] = rr[q]; }
    free(sl);
#elif defined(USE_THREADRANKS)
    tr_ptr[p_rank] = a; tr_nx[p_rank] = G->nx;
    BAR();
    const double *L = tr_ptr[left], *Rr = tr_ptr[right];
    int nxl = tr_nx[left], nxr = tr_nx[right];
    double *tl = malloc(sizeof(double) * nyz * 2), *trr = tl + nyz;
    for (int q = 0; q < nyz; q++) { tl[q] = L[(size_t)q * nxl + nxl - 2]; trr[q] = Rr[(size_t)q * nxr + 1]; }
    BAR();
    for (int q = 0; q < nyz; q++) { a[(size_t)q * G->nx] = tl[q]; a[(size_t)q * G->nx + G->Ntl + 1] = trr[q]; }
    free(tl);
    BAR();
#endif
}

/* gather rows q = q0 .. q0+nq-1 (row q = k*ny + j, all theta) of the distributed array a
 * into g on rank 0: g[(q-q0)*Gg->nx + i], periodic theta ghosts filled.  Streaming a
 * few rows at a time keeps rank 0's memory small for big runs. */
void par_gather_rows(const Grid *G, const double *a, int q0, int nq, const Grid *Gg, double *g)
{
    int P = p_size;
    if (P == 1 || G->global) {
        if (p_rank == 0) memcpy(g, a + (size_t)q0 * G->nx, sizeof(double) * (size_t)G->nx * nq);
        return;
    }
    int *sc = calloc(P, sizeof(int)), *sd = calloc(P, sizeof(int)), *rc = calloc(P, sizeof(int)), *rd = calloc(P, sizeof(int));
    double *sb = malloc(sizeof(double) * ((size_t)G->Ntl * nq + 1));
    for (int q = 0; q < nq; q++) for (int i = 1; i <= G->Ntl; i++) sb[(size_t)q * G->Ntl + i - 1] = a[(size_t)(q0 + q) * G->nx + i];
    sc[0] = G->Ntl * nq;
    double *rb = NULL;
    if (p_rank == 0) {
        rb = malloc(sizeof(double) * (size_t)G->Nt * nq);
        for (int p = 0, o = 0; p < P; p++) { int c, off; par_block(G->Nt, P, p, &c, &off); rc[p] = c * nq; rd[p] = o; o += rc[p]; }
    }
    par_alltoallv(sb, sc, sd, rb, rc, rd);
    if (p_rank == 0) {
        for (int p = 0; p < P; p++) {
            int c, off; par_block(G->Nt, P, p, &c, &off);
            const double *s = rb + rd[p];
            for (int q = 0; q < nq; q++) for (int i = 0; i < c; i++) g[(size_t)q * Gg->nx + off + i + 1] = s[(size_t)q * c + i];
        }
        for (int q = 0; q < nq; q++) { g[(size_t)q * Gg->nx] = g[(size_t)q * Gg->nx + Gg->Nt]; g[(size_t)q * Gg->nx + Gg->Nt + 1] = g[(size_t)q * Gg->nx + 1]; }
        free(rb);
    }
    free(sb); free(sc); free(sd); free(rc); free(rd);
}

/* inverse: rank 0's rows g -> rows q0.. of every rank's slab (halo NOT refreshed) */
void par_scatter_rows(const Grid *G, double *a, int q0, int nq, const Grid *Gg, const double *g)
{
    int P = p_size;
    if (P == 1 || G->global) { memcpy(a + (size_t)q0 * G->nx, g, sizeof(double) * (size_t)G->nx * nq); return; }
    int *sc = calloc(P, sizeof(int)), *sd = calloc(P, sizeof(int)), *rc = calloc(P, sizeof(int)), *rd = calloc(P, sizeof(int));
    double *sb = NULL;
    if (p_rank == 0) {
        sb = malloc(sizeof(double) * (size_t)G->Nt * nq);
        for (int p = 0, o = 0; p < P; p++) {
            int c, off; par_block(G->Nt, P, p, &c, &off);
            sc[p] = c * nq; sd[p] = o;
            for (int q = 0; q < nq; q++) for (int i = 0; i < c; i++) sb[o + (size_t)q * c + i] = g[(size_t)q * Gg->nx + off + i + 1];
            o += sc[p];
        }
    }
    double *rb = malloc(sizeof(double) * ((size_t)G->Ntl * nq + 1));
    rc[0] = G->Ntl * nq;
    par_alltoallv(sb, sc, sd, rb, rc, rd);
    for (int q = 0; q < nq; q++) for (int i = 1; i <= G->Ntl; i++) a[(size_t)(q0 + q) * G->nx + i] = rb[(size_t)q * G->Ntl + i - 1];
    free(sb); free(rb); free(sc); free(sd); free(rc); free(rd);
}

/* whole-array versions (used for VTK/xz output and regridding) */
void par_gather(const Grid *G, const double *a, const Grid *Gg, double *g)
{
    par_gather_rows(G, a, 0, G->ny * G->nz, Gg, g);
}

void par_scatter(const Grid *G, double *a, const Grid *Gg, const double *g)
{
    par_scatter_rows(G, a, 0, G->ny * G->nz, Gg, g);
    halo_theta(G, a);
}

#ifdef USE_THREADRANKS
/* ---- emulation driver: run P copies of the solver as threads ---- */
typedef struct { int argc; char **argv; int rank; int ret; } TRArg;
int rbc_main(int argc, char **argv);
static void *tr_run(void *v)
{
    TRArg *A = v; tr_rank = A->rank;
    A->ret = rbc_main(A->argc, A->argv);
    return NULL;
}
int main(int argc, char **argv)
{
    const char *e = getenv("RBC_RANKS");
    tr_size = e ? atoi(e) : 2;
    if (tr_size < 1 || tr_size > 1024) tr_size = 2;
    pthread_barrier_init(&tr_bar, NULL, tr_size);
    pthread_t th[1024]; TRArg A[1024];
    for (int r = 0; r < tr_size; r++) { A[r] = (TRArg){ argc, argv, r, 0 }; pthread_create(&th[r], NULL, tr_run, &A[r]); }
    for (int r = 0; r < tr_size; r++) pthread_join(th[r], NULL);
    return A[0].ret;
}
#endif

/* Apply fn to every full theta line (j = 1..jmax, all k) of the distributed array a.
 * Lines are gathered by a transpose theta-slabs -> z-slabs and scattered back. */
void par_theta_lines(const Grid *G, double *a, int jmax, void (*fn)(double *line, int n, int j, void *ctx), void *ctx)
{
    int P = G->global ? 1 : p_size, me = G->global ? 0 : p_rank, Nt = G->Nt, Ntl = G->Ntl, Nz = G->Nz;
    if (P == 1) {        /* serial fast path: theta lines are contiguous in memory */
#pragma omp parallel for collapse(2) schedule(static)
        for (int k = 1; k <= Nz; k++)
            for (int j = 1; j <= jmax; j++) fn(a + IDX(G, 1, j, k), Nt, j, ctx);
        halo_theta(G, a);
        return;
    }
    int *zc = malloc(6 * P * sizeof(int)), *zo = zc + P, *tc = zo + P, *to = tc + P, *sc = to + P, *sd = sc + P;
    int *rc = calloc(2 * P, sizeof(int)), *rd = rc + P;      /* calloc: silences a false "may be used uninitialized" */
    for (int q = 0; q < P; q++) { par_block(Nz, P, q, &zc[q], &zo[q]); par_block(Nt, P, q, &tc[q], &to[q]); }
    int nzl = zc[me];
    size_t nline = (size_t)nzl * jmax;
    double *L = malloc(sizeof(double) * (nline * Nt + 1));
    size_t big = (size_t)Ntl * jmax * Nz; if (nline * Nt > big) big = nline * Nt;
    double *sb = calloc(big + 1, sizeof(double)), *rb = malloc(sizeof(double) * (big + 1));
    for (int q = 0, o = 0; q < P; q++) {
        sc[q] = zc[q] * jmax * Ntl; sd[q] = o;
        for (int kk = 0; kk < zc[q]; kk++) for (int j = 1; j <= jmax; j++) for (int i = 1; i <= Ntl; i++)
            sb[o++] = a[IDX(G, i, j, zo[q] + kk + 1)];
    }
    for (int p = 0, o = 0; p < P; p++) { rc[p] = nzl * jmax * tc[p]; rd[p] = o; o += rc[p]; }
    if (P == 1) memcpy(rb, sb, sizeof(double) * sc[0]); else par_alltoallv(sb, sc, sd, rb, rc, rd);
    for (int p = 0; p < P; p++) {
        const double *s = rb + rd[p]; size_t c = 0;
        for (int kk = 0; kk < nzl; kk++) for (int j = 0; j < jmax; j++) for (int i = 0; i < tc[p]; i++)
            L[((size_t)kk * jmax + j) * Nt + to[p] + i] = s[c++];
    }
#pragma omp parallel for schedule(static)
    for (size_t ln = 0; ln < nline; ln++) fn(L + ln * Nt, Nt, (int)(ln % jmax) + 1, ctx);
    for (int q = 0, o = 0; q < P; q++) {
        sc[q] = nzl * jmax * tc[q]; sd[q] = o;
        for (int kk = 0; kk < nzl; kk++) for (int j = 0; j < jmax; j++) for (int i = 0; i < tc[q]; i++)
            sb[o++] = L[((size_t)kk * jmax + j) * Nt + to[q] + i];
    }
    for (int p = 0, o = 0; p < P; p++) { rc[p] = zc[p] * jmax * Ntl; rd[p] = o; o += rc[p]; }
    if (P == 1) memcpy(rb, sb, sizeof(double) * sc[0]); else par_alltoallv(sb, sc, sd, rb, rc, rd);
    for (int p = 0; p < P; p++) {
        const double *s = rb + rd[p]; size_t c = 0;
        for (int kk = 0; kk < zc[p]; kk++) for (int j = 1; j <= jmax; j++) for (int i = 1; i <= Ntl; i++)
            a[IDX(G, i, j, zo[p] + kk + 1)] = s[c++];
    }
    halo_theta(G, a);
    free(zc); free(rc); free(L); free(sb); free(rb);
}
