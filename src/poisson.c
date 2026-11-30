/* poisson.c -- direct pressure solver for div(grad phi) = rhs on the staggered
 * cylindrical grid, homogeneous Neumann at plates, interfaces and sidewall.
 *   1. real FFT in theta               -> modes m = 0..Nt/2
 *   2. z eigen-transform (stretched, block diagonal across stacked cells)
 *   3. tridiagonal solve in r for each (m, z-eigenvalue)
 *   4. inverse z transform, inverse FFT
 * Exact to round-off; no iterations.  Each stacked cell is an independent
 * Neumann problem because the z-coupling across an interface face is zero. */
#include "rbc.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <fftw3.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static RBC_TLS int Nt, Nr, Nz, Nm, Pn, me, *zc_, *zo_, *mc_, *mo_, *tc_, *to_;
static RBC_TLS double *Wf, *Wb, *lam, *km;     /* z transforms, eigenvalues, theta wavenumbers */
static RBC_TLS double *ar, *cr, *br0;          /* r tridiagonal pieces (without m, lambda) */
static RBC_TLS double *hat;                    /* (Nm, Nr, Nz) complex */
static RBC_TLS fftw_plan pf, pb;
/* r-diagonalization alternative (used when Nr < Nz): per theta mode m, eigen-decompose
 * the r operator (which depends on m) and solve tridiagonal systems in z.  Cost per
 * point O(Nr) instead of O(Nz), a large saving for tall/thin cells. */
static RBC_TLS int use_r = 0;
static RBC_TLS double *Rf, *Rb, *lamr;   /* per local mode: Nr x Nr transforms, Nr eigenvalues */
static RBC_TLS double *az, *cz;          /* z tridiagonal pieces */

void poisson_init(const Grid *G)
{
    Nt = G->Nt; Nr = G->Nr; Nz = G->Nz; Nm = Nt / 2 + 1;
    /* --- z operator: S (symmetric), M = diag(dzf); Stilde = M^-1/2 S M^-1/2 --- */
    double *d = calloc(Nz, sizeof(double)), *e = calloc(Nz, sizeof(double));
    double *V = malloc((size_t)Nz * Nz * sizeof(double));
    for (int k = 1; k <= Nz; k++) {
        double lo = G->zwall[k] ? 0.0 : 1.0 / G->dzc[k];
        double hi = G->zwall[k + 1] ? 0.0 : 1.0 / G->dzc[k + 1];
        d[k - 1] = -(lo + hi) / G->dzf[k];
        if (k < Nz) e[k - 1] = hi / sqrt(G->dzf[k] * G->dzf[k + 1]);
    }
    if (tridiag_eig(Nz, d, e, V)) { fprintf(stderr, "z eigen-decomposition failed\n"); exit(1); }
    lam = malloc(Nz * sizeof(double));
    Wf = malloc((size_t)Nz * Nz * sizeof(double));
    Wb = malloc((size_t)Nz * Nz * sizeof(double));
    double lmax = 0;
    for (int l = 0; l < Nz; l++) { lam[l] = d[l]; if (fabs(d[l]) > lmax) lmax = fabs(d[l]); }
    for (int l = 0; l < Nz; l++) if (fabs(lam[l]) < 1e-11 * lmax) lam[l] = 0.0;  /* Neumann null modes */
    for (int k = 0; k < Nz; k++)
        for (int l = 0; l < Nz; l++) {
            double s = sqrt(G->dzf[k + 1]);
            Wf[(size_t)l * Nz + k] = V[(size_t)k * Nz + l] * s;   /* phihat_l = sum_k Wf[l][k] phi_k */
            Wb[(size_t)k * Nz + l] = V[(size_t)k * Nz + l] / s;   /* phi_k = sum_l Wb[k][l] phihat_l */
        }
    free(d); free(e); free(V);
    /* --- theta modified wavenumbers --- */
    km = malloc(Nm * sizeof(double));
    for (int m = 0; m < Nm; m++) km[m] = (2.0 - 2.0 * cos(m * G->dth)) / (G->dth * G->dth);
    /* --- r operator --- */
    ar = calloc(Nr, sizeof(double)); cr = calloc(Nr, sizeof(double)); br0 = calloc(Nr, sizeof(double));
    for (int j = 1; j <= Nr; j++) {
        double vol = G->rc[j] * G->drf[j];
        double a = (j > 1) ? G->rf[j] / (G->drc[j] * vol) : 0.0;
        double c = (j < Nr) ? G->rf[j + 1] / (G->drc[j + 1] * vol) : 0.0;
        ar[j - 1] = a; cr[j - 1] = c; br0[j - 1] = -(a + c);
    }
    Pn = G->global ? 1 : par_size(); me = G->global ? 0 : par_rank();
    zc_ = malloc(6 * Pn * sizeof(int)); zo_ = zc_ + Pn; mc_ = zo_ + Pn; mo_ = mc_ + Pn; tc_ = mo_ + Pn; to_ = tc_ + Pn;
    for (int q = 0; q < Pn; q++) {
        par_block(Nz, Pn, q, &zc_[q], &zo_[q]); par_block(Nm, Pn, q, &mc_[q], &mo_[q]); par_block(Nt, Pn, q, &tc_[q], &to_[q]);
    }
    hat = fftw_malloc(sizeof(double) * 2 * (size_t)(Pn > 1 ? mc_[me] : Nm) * Nr * Nz + 16);
    {
        const char *e = getenv("RBC_POISSON_DIR");          /* "r" or "z" forces a choice (testing) */
        use_r = e ? (e[0] == 'r') : (Nr < Nz);
    }
    if (use_r) {
        int nml = Pn > 1 ? mc_[me] : Nm, m0 = Pn > 1 ? mo_[me] : 0;
        Rf = malloc(sizeof(double) * (size_t)nml * Nr * Nr);
        Rb = malloc(sizeof(double) * (size_t)nml * Nr * Nr);
        lamr = malloc(sizeof(double) * (size_t)nml * Nr);
        double *dd = malloc(Nr * sizeof(double)), *ee = malloc(Nr * sizeof(double)), *VV = malloc(sizeof(double) * Nr * Nr);
        for (int mm = 0; mm < nml; mm++) {
            int m = m0 + mm;
            for (int j = 1; j <= Nr; j++) {             /* W L symmetric, W = diag(rc drf) */
                double w = G->rc[j] * G->drf[j];
                double lo = (j > 1) ? G->rf[j] / G->drc[j] : 0.0, hi = (j < Nr) ? G->rf[j + 1] / G->drc[j + 1] : 0.0;
                dd[j - 1] = (-(lo + hi) - km[m] * w / (G->rc[j] * G->rc[j])) / w;
                if (j < Nr) ee[j - 1] = hi / sqrt(w * G->rc[j + 1] * G->drf[j + 1]);
            }
            if (tridiag_eig(Nr, dd, ee, VV)) { fprintf(stderr, "r eigen-decomposition failed\n"); exit(1); }
            double lmx = 0; for (int l = 0; l < Nr; l++) lmx = fmax(lmx, fabs(dd[l]));
            for (int l = 0; l < Nr; l++) lamr[(size_t)mm * Nr + l] = (m == 0 && fabs(dd[l]) < 1e-11 * lmx) ? 0.0 : dd[l];
            for (int j = 0; j < Nr; j++) {
                double sw = sqrt(G->rc[j + 1] * G->drf[j + 1]);
                for (int l = 0; l < Nr; l++) {
                    Rf[((size_t)mm * Nr + l) * Nr + j] = VV[(size_t)j * Nr + l] * sw;
                    Rb[((size_t)mm * Nr + j) * Nr + l] = VV[(size_t)j * Nr + l] / sw;
                }
            }
        }
        free(dd); free(ee); free(VV);
        az = malloc(Nz * sizeof(double)); cz = malloc(Nz * sizeof(double));
        for (int k = 1; k <= Nz; k++) {
            az[k - 1] = (k > 1 && !G->zwall[k]) ? 1.0 / (G->dzf[k] * G->dzc[k]) : 0.0;
            cz[k - 1] = (k < Nz && !G->zwall[k + 1]) ? 1.0 / (G->dzf[k] * G->dzc[k + 1]) : 0.0;
        }
    }
    double *bin = fftw_malloc(sizeof(double) * Nt);
    fftw_complex *bout = fftw_malloc(sizeof(fftw_complex) * Nm);
    par_lock();                       /* the FFTW planner is not thread-safe */
    pf = fftw_plan_dft_r2c_1d(Nt, bin, bout, FFTW_ESTIMATE);
    pb = fftw_plan_dft_c2r_1d(Nt, bout, bin, FFTW_ESTIMATE);
    par_unlock();
    fftw_free(bin); fftw_free(bout);
}

#define HAT(m, j, k) (hat + 2 * (((size_t)(m) * Nr + (j)) * Nz + (k)))

/* z-transform, r-tridiagonal solve, inverse z-transform for local modes mm = 0..nm-1
 * (global mode index m0 + mm); hat layout (mm, j, k) */
static void solve_modes(const Grid *G, int nm, int m0)
{
#pragma omp parallel
    {
        double *tr = malloc(sizeof(double) * 2 * Nz);
        double *xr = malloc(sizeof(double) * Nr), *xi = malloc(sizeof(double) * Nr);
        double *bb = malloc(sizeof(double) * Nr), *cc = malloc(sizeof(double) * Nr), *w = malloc(sizeof(double) * Nr);
#pragma omp for schedule(dynamic)
        for (int mm = 0; mm < nm; mm++) {
            int m = m0 + mm;
            for (int j = 0; j < Nr; j++) {
                double *h = HAT(mm, j, 0);
                for (int l = 0; l < Nz; l++) {
                    double sr = 0, si = 0; const double *wf = Wf + (size_t)l * Nz;
                    for (int k = 0; k < Nz; k++) { sr += wf[k] * h[2 * k]; si += wf[k] * h[2 * k + 1]; }
                    tr[2 * l] = sr; tr[2 * l + 1] = si;
                }
                memcpy(h, tr, sizeof(double) * 2 * Nz);
            }
            for (int l = 0; l < Nz; l++) {
                for (int j = 0; j < Nr; j++) {
                    bb[j] = br0[j] - km[m] / (G->rc[j + 1] * G->rc[j + 1]) + lam[l];
                    cc[j] = cr[j];
                    xr[j] = HAT(mm, j, l)[0]; xi[j] = HAT(mm, j, l)[1];
                }
                if (m == 0 && lam[l] == 0.0) { bb[0] = 1.0; cc[0] = 0.0; xr[0] = 0.0; xi[0] = 0.0; }
                thomas(Nr, ar, bb, cc, xr, w);
                thomas(Nr, ar, bb, cc, xi, w);
                for (int j = 0; j < Nr; j++) { HAT(mm, j, l)[0] = xr[j]; HAT(mm, j, l)[1] = xi[j]; }
            }
            for (int j = 0; j < Nr; j++) {
                double *h = HAT(mm, j, 0);
                for (int k = 0; k < Nz; k++) {
                    double sr = 0, si = 0; const double *wb = Wb + (size_t)k * Nz;
                    for (int l = 0; l < Nz; l++) { sr += wb[l] * h[2 * l]; si += wb[l] * h[2 * l + 1]; }
                    tr[2 * k] = sr; tr[2 * k + 1] = si;
                }
                memcpy(h, tr, sizeof(double) * 2 * Nz);
            }
        }
        free(tr); free(xr); free(xi); free(bb); free(cc); free(w);
    }
}

/* r-diagonalized variant of solve_modes: r eigen-transform, z tridiagonal, inverse */
static void solve_modes_r(const Grid *G, int nm, int m0)
{
#pragma omp parallel
    {
        double *tr = malloc(sizeof(double) * 2 * Nr);
        double *xr = malloc(sizeof(double) * Nz), *xi = malloc(sizeof(double) * Nz);
        double *bb = malloc(sizeof(double) * Nz), *aa = malloc(sizeof(double) * Nz), *cc = malloc(sizeof(double) * Nz), *w = malloc(sizeof(double) * Nz);
#pragma omp for schedule(dynamic)
        for (int mm = 0; mm < nm; mm++) {
            int m = m0 + mm;
            const double *F_ = Rf + (size_t)mm * Nr * Nr, *B_ = Rb + (size_t)mm * Nr * Nr, *lr = lamr + (size_t)mm * Nr;
            for (int k = 0; k < Nz; k++) {                   /* forward r transform */
                for (int l = 0; l < Nr; l++) {
                    double sr = 0, si = 0; const double *f = F_ + (size_t)l * Nr;
                    for (int j = 0; j < Nr; j++) { const double *h = HAT(mm, j, k); sr += f[j] * h[0]; si += f[j] * h[1]; }
                    tr[2 * l] = sr; tr[2 * l + 1] = si;
                }
                for (int l = 0; l < Nr; l++) { double *h = HAT(mm, l, k); h[0] = tr[2 * l]; h[1] = tr[2 * l + 1]; }
            }
            for (int l = 0; l < Nr; l++) {                   /* z tridiagonal for each r-mode */
                for (int k = 0; k < Nz; k++) {
                    aa[k] = az[k]; cc[k] = cz[k]; bb[k] = -az[k] - cz[k] + lr[l];
                    xr[k] = HAT(mm, l, k)[0]; xi[k] = HAT(mm, l, k)[1];
                }
                if (m == 0 && lr[l] == 0.0)                   /* Neumann null space: pin each cell */
                    for (int k = 0; k < Nz; k++)      /* first cell of every Neumann block (fluid cell or solid layer) */
                        if (G->zwall[k + 1]) { aa[k] = 0; cc[k] = 0; bb[k] = 1; xr[k] = xi[k] = 0; }
                thomas(Nz, aa, bb, cc, xr, w);
                thomas(Nz, aa, bb, cc, xi, w);
                for (int k = 0; k < Nz; k++) { HAT(mm, l, k)[0] = xr[k]; HAT(mm, l, k)[1] = xi[k]; }
            }
            for (int k = 0; k < Nz; k++) {                   /* inverse r transform */
                for (int j = 0; j < Nr; j++) {
                    double sr = 0, si = 0; const double *b = B_ + (size_t)j * Nr;
                    for (int l = 0; l < Nr; l++) { const double *h = HAT(mm, l, k); sr += b[l] * h[0]; si += b[l] * h[1]; }
                    tr[2 * j] = sr; tr[2 * j + 1] = si;
                }
                for (int j = 0; j < Nr; j++) { double *h = HAT(mm, j, k); h[0] = tr[2 * j]; h[1] = tr[2 * j + 1]; }
            }
        }
        free(tr); free(xr); free(xi); free(bb); free(aa); free(cc); free(w);
    }
}

/* distributed version: theta slabs -> z slabs (FFT) -> mode slabs (z, r solves) and back */
static void poisson_solve_par(const Grid *G, double *a)
{
    int P = Pn, Ntl = G->Ntl, nzl = zc_[me], nml = mc_[me];
    int *sc = malloc(4 * P * sizeof(int)), *sd = sc + P, *rc = sd + P, *rd = rc + P;
    size_t nline = (size_t)nzl * Nr;
    double *L = malloc(sizeof(double) * (nline * Nt + 1));
    double *H1 = malloc(sizeof(double) * (2 * nline * Nm + 1));
    size_t big = (size_t)Ntl * Nr * Nz;
    if (2 * nline * Nm > big) big = 2 * nline * Nm;
    if (2 * (size_t)nml * Nr * Nz > big) big = 2 * (size_t)nml * Nr * Nz;
    if (nline * Nt > big) big = nline * Nt;
    double *sb = malloc(sizeof(double) * (big + 1)), *rb = malloc(sizeof(double) * (big + 1));
    /* A: theta slabs -> z slabs */
    for (int q = 0, o = 0; q < P; q++) {
        sc[q] = zc_[q] * Nr * Ntl; sd[q] = o;
        for (int kk = 0; kk < zc_[q]; kk++) for (int j = 1; j <= Nr; j++) for (int i = 1; i <= Ntl; i++)
            sb[o++] = a[IDX(G, i, j, zo_[q] + kk + 1)];
    }
    for (int p = 0, o = 0; p < P; p++) { rc[p] = nzl * Nr * tc_[p]; rd[p] = o; o += rc[p]; }
    par_alltoallv(sb, sc, sd, rb, rc, rd);
    for (int p = 0; p < P; p++) {
        const double *s = rb + rd[p]; size_t c = 0;
        for (int kk = 0; kk < nzl; kk++) for (int j = 0; j < Nr; j++) for (int i = 0; i < tc_[p]; i++)
            L[((size_t)kk * Nr + j) * Nt + to_[p] + i] = s[c++];
    }
#pragma omp parallel
    {
        fftw_complex *out = fftw_malloc(sizeof(fftw_complex) * Nm);
        double *in = fftw_malloc(sizeof(double) * Nt);
#pragma omp for schedule(static)
        for (size_t ln = 0; ln < nline; ln++) {
            memcpy(in, L + ln * Nt, sizeof(double) * Nt);
            fftw_execute_dft_r2c(pf, in, out);
            for (int m = 0; m < Nm; m++) { H1[2 * (ln * Nm + m)] = out[m][0]; H1[2 * (ln * Nm + m) + 1] = out[m][1]; }
        }
        fftw_free(out); fftw_free(in);
    }
    /* B: z slabs -> mode slabs */
    for (int q = 0, o = 0; q < P; q++) {
        sc[q] = 2 * mc_[q] * nzl * Nr; sd[q] = o;
        for (int mm = 0; mm < mc_[q]; mm++) for (int kk = 0; kk < nzl; kk++) for (int j = 0; j < Nr; j++) {
            size_t src = 2 * (((size_t)kk * Nr + j) * Nm + mo_[q] + mm);
            sb[o++] = H1[src]; sb[o++] = H1[src + 1];
        }
    }
    for (int p = 0, o = 0; p < P; p++) { rc[p] = 2 * nml * zc_[p] * Nr; rd[p] = o; o += rc[p]; }
    par_alltoallv(sb, sc, sd, rb, rc, rd);
    for (int p = 0; p < P; p++) {
        const double *s = rb + rd[p]; size_t c = 0;
        for (int mm = 0; mm < nml; mm++) for (int kk = 0; kk < zc_[p]; kk++) for (int j = 0; j < Nr; j++) {
            double *h = HAT(mm, j, zo_[p] + kk); h[0] = s[c++]; h[1] = s[c++];
        }
    }
    if (use_r) solve_modes_r(G, nml, mo_[me]); else solve_modes(G, nml, mo_[me]);
    /* B back: mode slabs -> z slabs */
    for (int q = 0, o = 0; q < P; q++) {
        sc[q] = 2 * nml * zc_[q] * Nr; sd[q] = o;
        for (int mm = 0; mm < nml; mm++) for (int kk = 0; kk < zc_[q]; kk++) for (int j = 0; j < Nr; j++) {
            double *h = HAT(mm, j, zo_[q] + kk); sb[o++] = h[0]; sb[o++] = h[1];
        }
    }
    for (int p = 0, o = 0; p < P; p++) { rc[p] = 2 * mc_[p] * nzl * Nr; rd[p] = o; o += rc[p]; }
    par_alltoallv(sb, sc, sd, rb, rc, rd);
    for (int p = 0; p < P; p++) {
        const double *s = rb + rd[p]; size_t c = 0;
        for (int mm = 0; mm < mc_[p]; mm++) for (int kk = 0; kk < nzl; kk++) for (int j = 0; j < Nr; j++) {
            size_t dst = 2 * (((size_t)kk * Nr + j) * Nm + mo_[p] + mm);
            H1[dst] = s[c++]; H1[dst + 1] = s[c++];
        }
    }
#pragma omp parallel
    {
        fftw_complex *in = fftw_malloc(sizeof(fftw_complex) * Nm);
        double *out = fftw_malloc(sizeof(double) * Nt);
#pragma omp for schedule(static)
        for (size_t ln = 0; ln < nline; ln++) {
            for (int m = 0; m < Nm; m++) { in[m][0] = H1[2 * (ln * Nm + m)]; in[m][1] = H1[2 * (ln * Nm + m) + 1]; }
            fftw_execute_dft_c2r(pb, in, out);
            for (int i = 0; i < Nt; i++) L[ln * Nt + i] = out[i] / Nt;
        }
        fftw_free(in); fftw_free(out);
    }
    /* A back: z slabs -> theta slabs */
    for (int q = 0, o = 0; q < P; q++) {
        sc[q] = nzl * Nr * tc_[q]; sd[q] = o;
        for (int kk = 0; kk < nzl; kk++) for (int j = 0; j < Nr; j++) for (int i = 0; i < tc_[q]; i++)
            sb[o++] = L[((size_t)kk * Nr + j) * Nt + to_[q] + i];
    }
    for (int p = 0, o = 0; p < P; p++) { rc[p] = zc_[p] * Nr * Ntl; rd[p] = o; o += rc[p]; }
    par_alltoallv(sb, sc, sd, rb, rc, rd);
    for (int p = 0; p < P; p++) {
        const double *s = rb + rd[p]; size_t c = 0;
        for (int kk = 0; kk < zc_[p]; kk++) for (int j = 1; j <= Nr; j++) for (int i = 1; i <= Ntl; i++)
            a[IDX(G, i, j, zo_[p] + kk + 1)] = s[c++];
    }
    free(sc); free(L); free(H1); free(sb); free(rb);
}

void poisson_solve(const Grid *G, double *a)
{
    if (Pn > 1) { poisson_solve_par(G, a); return; }
    /* 1. forward FFT in theta */
#pragma omp parallel
    {
        double *in = fftw_malloc(sizeof(double) * Nt);
        fftw_complex *out = fftw_malloc(sizeof(fftw_complex) * Nm);
#pragma omp for collapse(2) schedule(static)
        for (int k = 1; k <= Nz; k++)
            for (int j = 1; j <= Nr; j++) {
                for (int i = 1; i <= Nt; i++) in[i - 1] = a[IDX(G, i, j, k)];
                fftw_execute_dft_r2c(pf, in, out);
                for (int m = 0; m < Nm; m++) { double *h = HAT(m, j - 1, k - 1); h[0] = out[m][0]; h[1] = out[m][1]; }
            }
        fftw_free(in); fftw_free(out);
    }
    /* 2-4. per theta mode */
    if (use_r) solve_modes_r(G, Nm, 0); else solve_modes(G, Nm, 0);
    /* 5. inverse FFT */
#pragma omp parallel
    {
        double *out = fftw_malloc(sizeof(double) * Nt);
        fftw_complex *in = fftw_malloc(sizeof(fftw_complex) * Nm);
#pragma omp for collapse(2) schedule(static)
        for (int k = 1; k <= Nz; k++)
            for (int j = 1; j <= Nr; j++) {
                for (int m = 0; m < Nm; m++) { double *h = HAT(m, j - 1, k - 1); in[m][0] = h[0]; in[m][1] = h[1]; }
                fftw_execute_dft_c2r(pb, in, out);
                for (int i = 1; i <= Nt; i++) a[IDX(G, i, j, k)] = out[i - 1] / Nt;
            }
        fftw_free(out); fftw_free(in);
    }
}

void poisson_free(void)
{
    free(Wf); free(Wb); free(lam); free(km); free(ar); free(cr); free(br0);
    fftw_free(hat); par_lock(); fftw_destroy_plan(pf); fftw_destroy_plan(pb); par_unlock(); free(zc_);
    if (use_r) { free(Rf); free(Rb); free(lamr); free(az); free(cz); }
}
