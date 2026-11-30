/* timestep.c -- adaptive dt and the low-storage RK3 (Wray) projection step.
 * Explicit by default; implicit_diffusion = 1 uses Crank-Nicolson (ADI) for r and z diffusion
 * with the Rai-Moin splitting (only H = R - L u is advanced explicitly). */
#include "rbc.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#define WTIME() omp_get_wtime()
#else
#include <time.h>
static double WTIME(void) { struct timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec + 1e-9 * s.tv_nsec; }
#endif

/* wall-clock time per part of the step (seconds), reported in the log */
RBC_TLS double g_tim[4];   /* 0 = right-hand sides, 1 = implicit/update, 2 = pressure solve, 3 = filter */

#define A(a, i, j, k) (a)[IDX(G, i, j, k)]

/* effective azimuthal spacing for the advective CFL: pi r / m_max on filtered rings */
static double arc_spacing(const Grid *G, const Params *P, int j)
{
    double arc = G->rc[j] * G->dth;
    if (P->axis_filter) {
        double eff = M_PI * G->rc[j] / axis_filter_mmax(G, G->rc[j]);
        if (eff > arc) arc = eff;
    }
    return arc;
}
/* spacing for the explicit azimuthal-diffusion limit: the largest eigenvalue of the filtered
 * operator is ~ (m_max / r)^2, i.e. 4 / (2 r / m_max)^2 */
static double arc_diff(const Grid *G, const Params *P, int j)
{
    double arc = G->rc[j] * G->dth;
    if (P->axis_filter) {
        double eff = 2.0 * G->rc[j] / axis_filter_mmax(G, G->rc[j]);
        if (eff > arc) arc = eff;
    }
    return arc;
}

double compute_dt(const Grid *G, const Params *P, const Fields *F)
{
    double nu = sqrt(P->Pr / P->Ra), kap = 1.0 / sqrt(P->Ra * P->Pr), dmax = fmax(nu, kap);
    /* per-row diffusivity relative to the reference fluid (1 for the reference fluid): other
     * fluids and resolved plates may diffuse faster; lumped plates have their own limit below */
    double *sc = malloc((G->Nz + 2) * sizeof(double));
    for (int k = 1; k <= G->Nz; k++) {
        if (G->cell_of_k[k] < 0) sc[k] = fmax(1.0, kap * G->lam[k] / G->cap[k] / dmax);   /* resolved plate */
        else if (G->hetero && (G->nuf[k] != 1.0 || G->lam[k] != G->cap[k]))
            sc[k] = fmax(nu * G->nuf[k], kap * G->lam[k] / G->cap[k]) / dmax;           /* another fluid */
        else sc[k] = 1.0;
    }
    double cadv = 0, cdif = 0, cfull = 0;
#pragma omp parallel for collapse(2) reduction(max:cadv, cdif, cfull)
    for (int k = 1; k <= G->Nz; k++)
        for (int j = 1; j <= G->Nr; j++) {
            double arc = arc_spacing(G, P, j);
            double dr = G->drf[j], dz = G->dzf[k];
            double ad = arc_diff(G, P, j);
            double full = 4.0 / (dr * dr) + 4.0 / (ad * ad) + 4.0 / (dz * dz);
            double d = P->implicit_diffusion ? 4.0 / (ad * ad) : full;
            if (G->lumped_k[k] >= 0) { full = 0; d = 0; }
            else if (G->cell_of_k[k] < 0 || sc[k] != 1.0) { full *= sc[k]; d *= sc[k]; }
            if (d > cdif) cdif = d;
            if (full > cfull) cfull = full;
            for (int i = 1; i <= G->Ntl; i++) {
                double ur = 0.5 * (A(F->qr, i, j, k) / (G->rf[j] > 0 ? G->rf[j] : G->rc[j]) + A(F->qr, i, j + 1, k) / G->rf[j + 1]);
                double ut = 0.5 * (A(F->ut, i, j, k) + A(F->ut, i + 1, j, k));
                double uz = 0.5 * (A(F->uz, i, j, k) + A(F->uz, i, j, k + 1));
                double c = fabs(ur) / dr + fabs(ut) / arc + fabs(uz) / dz;
                if (c > cadv) cadv = c;
            }
        }
    free(sc);
    double red[3] = { cadv, cdif, cfull }; if (!G->global) par_max(red, 3);
    cadv = red[0]; cdif = red[1]; cfull = red[2];
    double dt = P->dt_max;
    if (cadv > 0) dt = fmin(dt, P->cfl * 1.7 / cadv);  /* RK3 imaginary-axis limit ~1.73 */
    dt = fmin(dt, 0.8 * 2.5 / (dmax * cdif));          /* RK3 real-axis limit ~2.51 */
    /* implicit mode: the cross-derivative viscous terms stay explicit, so dt may exceed the
     * explicit diffusive limit only by implicit_dt_factor (stability tested in session 2) */
    if (P->implicit_diffusion) dt = fmin(dt, P->implicit_dt_factor * 0.8 * 2.5 / (dmax * cfull));
    /* lumped plates are advanced explicitly in explicit mode: relaxation rate kappa (glo + ghi + rim) / C */
    if (!P->implicit_diffusion)
        for (int p = 0; p < G->nplate; p++)
            if (G->pC[p] > 0) dt = fmin(dt, 0.8 * 2.5 * G->pC[p] / (kap * (G->pglo[p] + G->pghi[p] + G->prim[p])));
    return dt;
}

static const double gam[3] = { 8.0 / 15.0, 5.0 / 12.0, 3.0 / 4.0 };
static const double zet[3] = { 0.0, -17.0 / 60.0, -5.0 / 12.0 };

static void axpy2(size_t n, double *u, const double *r, double *o, double a, double b)
{
#pragma omp parallel for schedule(static)
    for (size_t q = 0; q < n; q++) { u[q] += a * r[q] + b * o[q]; o[q] = r[q]; }
}

void rk3_step(const Grid *G, const Params *P, Fields *F, double dt)
{
    for (int s = 0; s < 3; s++) {
        double al = gam[s] + zet[s];
        double w0 = WTIME();
        rhs_temperature(G, P, F, F->rT);
        rhs_momentum(G, P, F);
        double w1 = WTIME(); g_tim[0] += w1 - w0;
        if (P->axis_filter && !P->implicit_diffusion) {   /* implicit mode filters H below */
            axis_filter(G, F->rT, 0); axis_filter(G, F->rut, 0);
            axis_filter(G, F->ruz, 0); axis_filter(G, F->rqr, 1);
        }
        double w2 = WTIME(); g_tim[3] += w2 - w1;
        /* increment d = dt*(gamma*R + zeta*R_old) - alpha*dt*grad(p_old)  (incremental
         * projection: hydrostatic/pressure-balanced states give d = 0 exactly), then
         * optionally the implicit (CN/ADI) correction, then x += d */
        bc_periodic(G, F->p);
        double *X[4] = { F->T, F->ut, F->qr, F->uz }, *R[4] = { F->rT, F->rut, F->rqr, F->ruz };
        double *O[4] = { F->oT, F->out, F->oqr, F->ouz };
        for (int f = 0; f < 4; f++) {
            double *d = F->div, a = dt * gam[s], b = dt * zet[s], c = al * dt;
            double *r = R[f], *o = O[f], *x = X[f];
            if (P->implicit_diffusion) {
                /* Rai-Moin splitting: R = H + L u, with L exactly the operator inverted below.
                 * d = dt (gamma H + zeta H_old) + alpha dt L u ; then (I - alpha dt/2 L) delta = d */
                double *Lu = F->phi;                     /* free until the projection */
                implicit_apply_L(G, P, x, Lu, f);
#pragma omp parallel for schedule(static)
                for (size_t q = 0; q < F->n; q++) r[q] -= Lu[q];          /* r <- H = R - L u */
                if (P->axis_filter) axis_filter(G, r, f == 2);            /* filter only the explicit part */
#pragma omp parallel for schedule(static)
                for (size_t q = 0; q < F->n; q++) { d[q] = a * r[q] + b * o[q] + c * Lu[q]; o[q] = r[q]; }
            } else {
#pragma omp parallel for schedule(static)
                for (size_t q = 0; q < F->n; q++) { d[q] = a * r[q] + b * o[q]; o[q] = r[q]; }
            }
            if (f > 0) {
#pragma omp parallel for collapse(2) schedule(static)
                for (int k = 1; k <= G->Nz; k++)
                    for (int j = 1; j <= G->Nr; j++)
                        for (int i = 1; i <= G->Ntl; i++) {
                            double pc = A(F->p, i, j, k);
                            if (f == 1) A(d, i, j, k) -= c * (pc - A(F->p, i - 1, j, k)) / (G->rc[j] * G->dth);
                            else if (f == 2) { if (j >= 2) A(d, i, j, k) -= c * G->rf[j] * (pc - A(F->p, i, j - 1, k)) / G->drc[j]; }
                            else if (!G->zwall[k]) A(d, i, j, k) -= c * (pc - A(F->p, i, j, k - 1)) / G->dzc[k];
                        }
            }
            if (P->implicit_diffusion) implicit_correct(G, P, d, f, al * dt);
#pragma omp parallel for schedule(static)
            for (size_t q = 0; q < F->n; q++) x[q] += d[q];
        }
        bc_temperature(G, P, F->T);
        bc_velocity(G, F);
        double w3 = WTIME(); g_tim[1] += w3 - w2;
        /* projection: lap(phi) = div(u*) / (al dt) */
        compute_divergence(G, F, F->phi);
        double s_ = 1.0 / (al * dt);
#pragma omp parallel for schedule(static)
        for (size_t q = 0; q < F->n; q++) F->phi[q] *= s_;
        poisson_solve(G, F->phi);
        bc_periodic(G, F->phi);
        double w4 = WTIME(); g_tim[2] += w4 - w3;
        double c = al * dt;
#pragma omp parallel for collapse(2) schedule(static)
        for (int k = 1; k <= G->Nz; k++)
            for (int j = 1; j <= G->Nr; j++)
                for (int i = 1; i <= G->Ntl; i++) {
                    double ph = A(F->phi, i, j, k);
                    A(F->ut, i, j, k) -= c * (ph - A(F->phi, i - 1, j, k)) / (G->rc[j] * G->dth);
                    if (j >= 2) A(F->qr, i, j, k) -= c * G->rf[j] * (ph - A(F->phi, i, j - 1, k)) / G->drc[j];
                    if (!G->zwall[k]) A(F->uz, i, j, k) -= c * (ph - A(F->phi, i, j, k - 1)) / G->dzc[k];
                    A(F->p, i, j, k) += ph;
                }
        bc_velocity(G, F);
    }
}

/* Hydrostatic start: p such that grad p balances the buoyancy part that is a
 * gradient (exact for horizontally uniform T, e.g. the conduction profile).
 * Call after poisson_init() for a fresh start (a restart reads p). */
void init_pressure(const Grid *G, Fields *F)
{
    double *b = F->ruz;
    for (size_t q = 0; q < F->n; q++) b[q] = 0.0;
    for (int k = 2; k <= G->Nz; k++) {
        if (G->zwall[k]) continue;
        double wlo = G->zf[k] - G->zc[k - 1], whi = G->zc[k] - G->zf[k];
        for (int j = 1; j <= G->Nr; j++) for (int i = 1; i <= G->Ntl; i++)
            A(b, i, j, k) = (A(F->T, i, j, k - 1) * whi + A(F->T, i, j, k) * wlo) / (wlo + whi) * G->btf[k];
    }
    for (int k = 1; k <= G->Nz; k++) for (int j = 1; j <= G->Nr; j++) for (int i = 1; i <= G->Ntl; i++)
        A(F->p, i, j, k) = (A(b, i, j, k + 1) - A(b, i, j, k)) / G->dzf[k];
    poisson_solve(G, F->p);
    bc_periodic(G, F->p);
    for (size_t q = 0; q < F->n; q++) b[q] = 0.0;
}
