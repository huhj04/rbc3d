/* implicit.c -- optional semi-implicit (Crank-Nicolson, delta form, ADI) diffusion.
 * Each RK3 substep computes the explicit increment D = dt*(gamma*R + zeta*R_old)
 * (R contains ALL terms, including the full explicit viscous/diffusive term) and
 * then solves
 *      (I - b Lz)(I - b Lr) delta = D,     b = alpha*dt*nu/2  (kappa for T)
 * with 1D second-order operators in z and r and the same wall conditions as the
 * explicit operators.  This removes the diffusive dt limit from the clustered
 * wall grids (plates, interfaces, sidewall).  The r-operator omits the
 * theta-coupling of the vector Laplacian, which is allowed in delta form
 * (it changes only the O(dt^2) correction, not the steady state).
 * For T the z-line runs continuously through all stacked cells (interfaces
 * coupled implicitly, as recommended in the design report). */
#include "rbc.h"
#include <stdlib.h>
#include <math.h>

#define A(a, i, j, k) (a)[IDX(G, i, j, k)]

/* Two uses of the same 1D operators:
 *   solve mode (g_out == NULL):  d <- (I - b L)^-1 d
 *   apply mode (g_out != NULL):  g_out += L x   (operators built with b = 1, so L = I - M)
 * Apply mode gives the explicit L u^k needed by the Rai-Moin Crank-Nicolson splitting. */
static RBC_TLS double *g_out = NULL;

static void line_apply(int n, const double *a, const double *bb, const double *c,
                       const double *x, double *out, size_t stride, int m)
{
    for (int s = 0; s < n; s++) {
        const double *xs = x + (size_t)s * stride; double *os = out + (size_t)s * stride;
        double as = a[s], bs = bb[s], cs = c[s];
        for (int i = 0; i < m; i++) {
            double Mx = bs * xs[i];
            if (s > 0) Mx += as * xs[i - stride];
            if (s < n - 1) Mx += cs * xs[i + stride];
            os[i] += xs[i] - Mx;
        }
    }
}

/* Thomas factorization shared by many lines with the same coefficients:
 * w[s] and ib[s] = 1/bet[s] are computed once, then applied to blocks of lines that
 * are contiguous in theta (i), so the sweeps run over contiguous memory. */
typedef struct { int n; double *a, *w, *ib; } Fact;

static void fact_init(Fact *F, int n, const double *a, const double *b, const double *c)
{
    F->n = n; F->a = malloc(n * sizeof(double)); F->w = malloc(n * sizeof(double)); F->ib = malloc(n * sizeof(double));
    double bet = b[0];
    F->ib[0] = 1.0 / bet; F->w[0] = 0; F->a[0] = 0;
    for (int s = 1; s < n; s++) {
        F->w[s] = c[s - 1] / bet;
        bet = b[s] - a[s] * F->w[s];
        F->ib[s] = 1.0 / bet; F->a[s] = a[s];
    }
}
static void fact_free(Fact *F) { free(F->a); free(F->w); free(F->ib); }

/* solve for m lines at once: line i has its unknown s at d[s*stride + i] */
static void fact_apply(const Fact *F, double *d, size_t stride, int m)
{
    int n = F->n;
    for (int i = 0; i < m; i++) d[i] *= F->ib[0];
    for (int s = 1; s < n; s++) {
        double *x = d + (size_t)s * stride, *xp = x - stride, as = F->a[s], ib = F->ib[s];
#pragma omp simd
        for (int i = 0; i < m; i++) x[i] = (x[i] - as * xp[i]) * ib;
    }
    for (int s = n - 2; s >= 0; s--) {
        double *x = d + (size_t)s * stride, *xn = x + stride, ws = F->w[s + 1];
#pragma omp simd
        for (int i = 0; i < m; i++) x[i] -= ws * xn[i];
    }
}

/* z lines: cell-centered unknowns k = 1..Nz.
 * scalar = 1: interfaces are conducting (coupled); plates are Dirichlet.  Lumped-plate rows are
 *             identity rows (their value is set by the plate equation, see lumped_correct_T).
 * scalar = 0: every wall face (plates + interfaces) is a no-slip Dirichlet wall; the viscosity
 *             factor of each row's fluid scales the operator. */
static void zcoef_center(const Grid *G, double b, int scalar, double *a, double *bb, double *c)
{
    int Nz = G->Nz;
    for (int k = 1; k <= Nz; k++) {
        double lo, hi, dlo = 0, dhi = 0;   /* coupling and Dirichlet parts */
        if (k == 1) { lo = 0; dlo = 1.0 / (G->zc[1] - G->zf[1]); }
        else if (G->zwall[k] && !scalar) { lo = 0; dlo = 1.0 / (G->zc[k] - G->zf[k]); }
        else lo = 1.0 / G->dzc[k];
        if (k == Nz) { hi = 0; dhi = 1.0 / (G->zf[Nz + 1] - G->zc[Nz]); }
        else if (G->zwall[k + 1] && !scalar) { hi = 0; dhi = 1.0 / (G->zf[k + 1] - G->zc[k]); }
        else hi = 1.0 / G->dzc[k + 1];
        double s = scalar ? b / G->dzf[k] : b * G->nuf[k] / G->dzf[k];
        if (scalar && G->hetero) {         /* temperature: conductances, heat capacity */
            lo = (k == 1) ? 0 : G->gz[k]; dlo = (k == 1) ? G->gz[1] : 0;
            hi = (k == Nz) ? 0 : G->gz[k + 1]; dhi = (k == Nz) ? G->gz[Nz + 1] : 0;
            s = b / (G->cap[k] * G->dzf[k]);
            if (G->lumped_k[k] >= 0) { a[k - 1] = 0; c[k - 1] = 0; bb[k - 1] = 1; continue; }
        }
        a[k - 1] = -s * lo; c[k - 1] = -s * hi; bb[k - 1] = 1 + s * (lo + hi + dlo + dhi);
    }
}

static void zsolve_center(const Grid *G, double *d, double b, int scalar)
{
    int Nz = G->Nz;
    double *a = malloc(Nz * sizeof(double)), *bb = malloc(Nz * sizeof(double)), *c = malloc(Nz * sizeof(double));
    zcoef_center(G, b, scalar, a, bb, c);
    size_t stride = (size_t)G->nx * G->ny;
    if (g_out) {
#pragma omp parallel for schedule(static)
        for (int j = 1; j <= G->Nr + 1; j++) line_apply(Nz, a, bb, c, d + IDX(G, 1, j, 1), g_out + IDX(G, 1, j, 1), stride, G->Ntl);
        free(a); free(bb); free(c); return;
    }
    Fact F; fact_init(&F, Nz, a, bb, c);
#pragma omp parallel for schedule(static)
    for (int j = 1; j <= G->Nr + 1; j++) fact_apply(&F, d + IDX(G, 1, j, 1), stride, G->Ntl);
    fact_free(&F); free(a); free(bb); free(c);
}

/* z lines for u_z (faces k = 1..Nz+1; wall faces are identity rows with value 0) */
static void zsolve_face(const Grid *G, double *d, double b)
{
    int Nz = G->Nz, n = Nz + 1;
    double *a = malloc(n * sizeof(double)), *bb = malloc(n * sizeof(double)), *c = malloc(n * sizeof(double));
    for (int k = 1; k <= Nz + 1; k++) {
        int q = k - 1;
        if (G->zwall[k]) { a[q] = 0; c[q] = 0; bb[q] = 1; continue; }
        double s = b * G->nuf[k] / G->dzc[k], lo = 1.0 / G->dzf[k - 1], hi = 1.0 / G->dzf[k];
        a[q] = G->zwall[k - 1] ? 0 : -s * lo;   /* wall neighbour = 0 (Dirichlet) */
        c[q] = G->zwall[k + 1] ? 0 : -s * hi;
        bb[q] = 1 + s * (lo + hi);
    }
    size_t stride = (size_t)G->nx * G->ny;
    if (g_out) {
#pragma omp parallel for schedule(static)
        for (int j = 1; j <= G->Nr; j++) line_apply(n, a, bb, c, d + IDX(G, 1, j, 1), g_out + IDX(G, 1, j, 1), stride, G->Ntl);
        free(a); free(bb); free(c); return;
    }
    Fact F; fact_init(&F, n, a, bb, c);
#pragma omp parallel for schedule(static)
    for (int j = 1; j <= G->Nr; j++) {
        for (int k = 1; k <= Nz + 1; k++)
            if (G->zwall[k]) for (int i = 1; i <= G->Ntl; i++) A(d, i, j, k) = 0.0;
        fact_apply(&F, d + IDX(G, 1, j, 1), stride, G->Ntl);
    }
    fact_free(&F); free(a); free(bb); free(c);
}

/* r lines. type: 0 = scalar/u_z at centers (axis: no flux; sidewall: conducting (Dirichlet) or
 * insulating), 1 = u_theta (operator d/dr((1/r) d(r u)/dr), sidewall no-slip),
 * 2 = q_r at faces j = 2..Nr (operator r d/dr((1/r) dq/dr), q = 0 at axis and wall) */
static void rsolve1(const Grid *G, double *d, double b, int type, int dirichlet_wall, int kmin, int kmax, int only);
/* velocities: the r-operator uses the largest viscosity factor of the stack on every row (it must
 * not vary with z, see rsolve_T); the difference goes into the explicit part H = R - L u */
static void rsolve(const Grid *G, double *d, double b, int type, int dirichlet_wall, int kmin, int kmax)
{
    rsolve1(G, d, b * G->nufmax, type, dirichlet_wall, kmin, kmax, 0);
}
static void rsolve_T(const Grid *G, const Params *P, double *d, double b)
{
    /* The implicit r-operator must not vary with z, or the factored (ADI) z and r steps stop
     * commuting and lose their unconditional stability.  It therefore uses the largest
     * diffusivity (lambda / capacity) of the fluids and resolved plates on every row; the
     * difference to the true operator is carried exactly by the explicit part H = R - L u.
     * Lumped-plate rows are skipped: they are boundary values for the fluid lines. */
    rsolve1(G, d, b * G->cmaxT, 0, P->sidewall_conducting, 1, G->Nz, G->has_lumped ? 2 : 0);
}
static int rcoef(const Grid *G, double b, int type, int dirichlet_wall, double *a, double *bb, double *c)
{
    int Nr = G->Nr, n = (type == 2) ? Nr - 1 : Nr;
    if (type == 2) {
        for (int j = 2, q = 0; j <= Nr; j++, q++) {
            double rf = G->rf[j], hlo = 1.0 / (G->rc[j - 1] * G->drf[j - 1]), hhi = 1.0 / (G->rc[j] * G->drf[j]);
            double s = b * rf / G->drc[j];
            a[q] = (j > 2) ? -s * hlo : 0; c[q] = (j < Nr) ? -s * hhi : 0;
            bb[q] = 1 + s * (hlo + hhi);
        }
    } else {
        for (int j = 1; j <= Nr; j++) {
            double s = b / G->drf[j], lo = 0, hi = 0, dw = 0, diag_lo = 0, diag_hi = 0;
            if (type == 0) {
                double v = 1.0 / G->rc[j];
                if (j > 1) lo = v * G->rf[j] / G->drc[j];
                if (j < Nr) hi = v * G->rf[j + 1] / G->drc[j + 1];
                else if (dirichlet_wall) dw = v * G->R / G->drc[Nr + 1];
                diag_lo = lo; diag_hi = hi;
            } else {     /* u_theta: g_j = (rc_j u_j - rc_{j-1} u_{j-1}) / (rf_j drc_j) */
                if (j > 1) { lo = G->rc[j - 1] / (G->rf[j] * G->drc[j]); diag_lo = G->rc[j] / (G->rf[j] * G->drc[j]); }
                if (j < Nr) { hi = G->rc[j + 1] / (G->rf[j + 1] * G->drc[j + 1]); diag_hi = G->rc[j] / (G->rf[j + 1] * G->drc[j + 1]); }
                else dw = G->rc[Nr] / (G->R * G->drc[Nr + 1]);
            }
            a[j - 1] = -s * lo; c[j - 1] = -s * hi; bb[j - 1] = 1 + s * (diag_lo + diag_hi + dw);
        }
    }
    return n;
}
/* only: 0 = all k, 1 = fluid cells only, -1 = solid cells only, 2 = all but lumped-plate rows */
static void rsolve1(const Grid *G, double *d, double b, int type, int dirichlet_wall, int kmin, int kmax, int only)
{
    int Nr = G->Nr, n = (type == 2) ? Nr - 1 : Nr;
    if (n <= 0) return;
    double *a = malloc((Nr + 2) * sizeof(double)), *bb = malloc((Nr + 2) * sizeof(double)), *c = malloc((Nr + 2) * sizeof(double));
    rcoef(G, b, type, dirichlet_wall, a, bb, c);
    int j0 = (type == 2) ? 2 : 1;
    if (g_out) {
#pragma omp parallel for schedule(static)
        for (int k = kmin; k <= kmax; k++) {
            if (only == 1 && G->cell_of_k[k] < 0) continue;
            if (only == -1 && G->cell_of_k[k] >= 0) continue;
            if (only == 2 && G->lumped_k[k] >= 0) continue;
            line_apply(n, a, bb, c, d + IDX(G, 1, j0, k), g_out + IDX(G, 1, j0, k), (size_t)G->nx, G->Ntl);
        }
        free(a); free(bb); free(c); return;
    }
    Fact F; fact_init(&F, n, a, bb, c);
#pragma omp parallel for schedule(static)
    for (int k = kmin; k <= kmax; k++) {
        if (only == 1 && G->cell_of_k[k] < 0) continue;
        if (only == -1 && G->cell_of_k[k] >= 0) continue;
        if (only == 2 && G->lumped_k[k] >= 0) continue;
        fact_apply(&F, d + IDX(G, 1, j0, k), (size_t)G->nx, G->Ntl);
    }
    fact_free(&F); free(a); free(bb); free(c);
}

/* Temperature with lumped plates.  The plate rows are boundary values of the fluid lines, so by
 * linearity  delta = delta0 + sum_q delta_q W_q,  where delta0 is the factored (z, r) solve with
 * zero plate increments and W_q the same solve for a unit increment of plate q (uniform in theta).
 * The plate increments then follow from the plate equations (Crank-Nicolson coupling to the fluid
 * means next to it, backward Euler for the rim exchange with the wall), a small dense system:
 *   delta_p (1 + beta (glo + ghi) + 2 beta rim) - beta (glo <delta_below> + ghi <delta_above>) = d_p,
 *   beta = b / C_p,  b = alpha dt kappa / 2. */
static void lumped_correct_T(const Grid *G, const Params *P, double *d, double b)
{
    int np = G->nplate, Nz = G->Nz, Nr = G->Nr;
    int *pl = malloc(np * sizeof(int)), m = 0;                 /* lumped plates */
    for (int p = 0; p < np; p++) if (G->lumped_k[G->pk0[p]] == p && G->pk1[p] == G->pk0[p]) pl[m++] = p;
    double *dp = calloc(m, sizeof(double));
    for (int q = 0; q < m; q++) {
        int k = G->pk0[pl[q]];
        dp[q] = d[IDX(G, 1, 1, k)];
        for (int j = 0; j <= Nr + 1; j++) for (int i = 0; i <= G->Ntl + 1; i++) d[IDX(G, i, j, k)] = 0.0;
    }
    /* delta0 */
    zsolve_center(G, d, b, 1);
    rsolve_T(G, P, d, b);
    /* unit responses W_q(j, k) */
    double *za = malloc(Nz * sizeof(double)), *zb = malloc(Nz * sizeof(double)), *zcc = malloc(Nz * sizeof(double));
    double *ra = malloc((Nr + 2) * sizeof(double)), *rb = malloc((Nr + 2) * sizeof(double)), *rcc = malloc((Nr + 2) * sizeof(double));
    zcoef_center(G, b, 1, za, zb, zcc);
    rcoef(G, b * G->cmaxT, 0, P->sidewall_conducting, ra, rb, rcc);
    Fact Fz, Fr; fact_init(&Fz, Nz, za, zb, zcc); fact_init(&Fr, Nr, ra, rb, rcc);
    double *W = calloc((size_t)m * (Nz + 2) * (Nr + 2), sizeof(double)), *y = malloc(Nz * sizeof(double));
#define WQ(q, j, k) W[((size_t)(q) * (Nz + 2) + (k)) * (Nr + 2) + (j)]
    for (int q = 0; q < m; q++) {
        for (int k = 0; k < Nz; k++) y[k] = 0.0;
        y[G->pk0[pl[q]] - 1] = 1.0;
        fact_apply(&Fz, y, 1, 1);
        for (int k = 1; k <= Nz; k++) {
            if (y[k - 1] == 0.0) continue;
            for (int j = 1; j <= Nr; j++) WQ(q, j, k) = y[k - 1];
            if (G->lumped_k[k] < 0) fact_apply(&Fr, &WQ(q, 1, k), 1, 1);
        }
    }
    /* area means next to every plate: delta0 (collective) and the unit responses */
    double *v = calloc(2 * m + 1, sizeof(double)), area1 = 0;   /* area1: one theta column */
    for (int j = 1; j <= Nr; j++) {
        double a = G->rc[j] * G->drf[j];
        area1 += a;
        for (int i = 1; i <= G->Ntl; i++) v[2 * m] += a;
        for (int q = 0; q < m; q++) {
            int k = G->pk0[pl[q]];
            for (int i = 1; i <= G->Ntl; i++) { v[2 * q] += a * d[IDX(G, i, j, k - 1)]; v[2 * q + 1] += a * d[IDX(G, i, j, k + 1)]; }
        }
    }
    if (!G->global) par_sum(v, 2 * m + 1);
    double *M = calloc((size_t)m * m, sizeof(double)), *rhs = malloc(m * sizeof(double)), *x = malloc(m * sizeof(double));
    for (int p = 0; p < m; p++) {
        int ip = pl[p], k = G->pk0[ip];
        double beta = b / G->pC[ip], glo = G->pglo[ip], ghi = G->pghi[ip];
        M[p * m + p] += 1.0 + beta * (glo + ghi) + 2.0 * beta * G->prim[ip];
        for (int q = 0; q < m; q++) {
            double wlo = 0, whi = 0;
            for (int j = 1; j <= Nr; j++) { double a = G->rc[j] * G->drf[j]; wlo += a * WQ(q, j, k - 1); whi += a * WQ(q, j, k + 1); }
            M[p * m + q] -= beta * (glo * wlo + ghi * whi) / area1;
        }
        rhs[p] = dp[p] + beta * (glo * v[2 * p] + ghi * v[2 * p + 1]) / v[2 * m];
    }
    /* Gaussian elimination with partial pivoting (m <= n_cells - 1) */
    for (int c = 0; c < m; c++) {
        int pv = c;
        for (int r = c + 1; r < m; r++) if (fabs(M[r * m + c]) > fabs(M[pv * m + c])) pv = r;
        if (pv != c) { for (int q = 0; q < m; q++) { double t = M[c * m + q]; M[c * m + q] = M[pv * m + q]; M[pv * m + q] = t; }
                       double t = rhs[c]; rhs[c] = rhs[pv]; rhs[pv] = t; }
        for (int r = c + 1; r < m; r++) {
            double f = M[r * m + c] / M[c * m + c];
            for (int q = c; q < m; q++) M[r * m + q] -= f * M[c * m + q];
            rhs[r] -= f * rhs[c];
        }
    }
    for (int c = m - 1; c >= 0; c--) {
        double t = rhs[c];
        for (int q = c + 1; q < m; q++) t -= M[c * m + q] * x[q];
        x[c] = t / M[c * m + c];
    }
    /* delta = delta0 + sum_q delta_q W_q */
#pragma omp parallel for schedule(static)
    for (int k = 1; k <= Nz; k++)
        for (int q = 0; q < m; q++)
            for (int j = 1; j <= Nr; j++) {
                double w = WQ(q, j, k);
                if (w == 0.0) continue;
                for (int i = 1; i <= G->Ntl; i++) d[IDX(G, i, j, k)] += x[q] * w;
            }
    for (int q = 0; q < m; q++) {          /* plate rows incl. ghosts: exactly the plate increment */
        int k = G->pk0[pl[q]];
        for (int j = 0; j <= Nr + 1; j++) for (int i = 0; i <= G->Ntl + 1; i++) d[IDX(G, i, j, k)] = x[q];
    }
#undef WQ
    fact_free(&Fz); fact_free(&Fr);
    free(za); free(zb); free(zcc); free(ra); free(rb); free(rcc); free(W); free(y); free(v);
    free(M); free(rhs); free(x); free(dp); free(pl);
}

/* field: 0 = T, 1 = u_theta, 2 = q_r, 3 = u_z.  d holds the explicit increment on entry. */
#include <string.h>
void implicit_correct(const Grid *G, const Params *P, double *d, int field, double alpha_dt)
{
    /* debug switches: RBC_IMPL_DIRS = "zr" | "z" | "r", RBC_IMPL_FIELDS subset of "TtrZ" */
    static int init = 0, dz = 1, dr = 1; static char fl[8] = "TtrZ";
    if (!init) { const char *e = getenv("RBC_IMPL_DIRS"); if (e) { dz = strchr(e, 'z') != NULL; dr = strchr(e, 'r') != NULL; }
                 e = getenv("RBC_IMPL_FIELDS"); if (e) snprintf(fl, sizeof fl, "%s", e); init = 1; }
    if (!strchr(fl, "TtrZ"[field])) return;
    double D = (field == 0) ? 1.0 / sqrt(P->Ra * P->Pr) : sqrt(P->Pr / P->Ra);
    double b = 0.5 * alpha_dt * D;
    switch (field) {
    case 0:
        if (G->has_lumped && dz && dr) { lumped_correct_T(G, P, d, b); break; }
        if (dz) zsolve_center(G, d, b, 1);
        if (dr) rsolve_T(G, P, d, b);
        break;
    case 1: if (dz) zsolve_center(G, d, b, 0); if (dr) rsolve(G, d, b, 1, 1, 1, G->Nz); break;
    case 2: if (dz) zsolve_center(G, d, b, 0); if (dr) rsolve(G, d, b, 2, 1, 1, G->Nz); break;
    case 3: if (dz) zsolve_face(G, d, b); if (dr) rsolve(G, d, b, 0, 1, 2, G->Nz); break;
    }
}

/* out = D * (Lz + Lr) x with exactly the operators inverted above (D = nu, or kappa for T;
 * solid plates: lambda / capacity included).  Used for the Rai-Moin CN splitting. */
void implicit_apply_L(const Grid *G, const Params *P, const double *x, double *out, int field)
{
    for (size_t q = 0; q < (size_t)G->nx * G->ny * G->nz; q++) out[q] = 0.0;
    g_out = out;
    double *xx = (double *)x;                /* builders take a non-const pointer; x is only read */
    switch (field) {
    case 0: zsolve_center(G, xx, 1.0, 1); rsolve_T(G, P, xx, 1.0); break;
    case 1: zsolve_center(G, xx, 1.0, 0); rsolve(G, xx, 1.0, 1, 1, 1, G->Nz); break;
    case 2: zsolve_center(G, xx, 1.0, 0); rsolve(G, xx, 1.0, 2, 1, 1, G->Nz); break;
    case 3: zsolve_face(G, xx, 1.0); rsolve(G, xx, 1.0, 0, 1, 2, G->Nz); break;
    }
    g_out = NULL;
    double D = (field == 0) ? 1.0 / sqrt(P->Ra * P->Pr) : sqrt(P->Pr / P->Ra);
#pragma omp parallel for schedule(static)
    for (size_t q = 0; q < (size_t)G->nx * G->ny * G->nz; q++) out[q] *= D;
    if (field == 0 && G->has_lumped) lumped_rhs(G, P, x, out);   /* plate rows: the plate operator */
}
