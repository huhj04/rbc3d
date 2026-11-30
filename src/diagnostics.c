/* diagnostics.c -- Nusselt numbers (hot plate, cold plate, volume), kinetic
 * energy, effective Ra per cell, and the stabilization test.
 * Only the outermost plates (bottom of cell 1, top of cell N) are used for the
 * plate Nusselt numbers; both are held at fixed temperature. */
#include "rbc.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define A(a, i, j, k) (a)[IDX(G, i, j, k)]

/* one-sided 2nd-order wall derivative: f(0)=f0, f(h1)=f1, f(h2)=f2 */
static double dwall(double f0, double f1, double f2, double h1, double h2)
{
    return (h2 * h2 * (f1 - f0) - h1 * h1 * (f2 - f0)) / (h1 * h2 * (h2 - h1));
}

/* area-weighted mean temperature on z-face kface (interface: flux-continuous value; the face of
 * a lumped plate has the plate temperature) */
double interface_mean_T(const Grid *G, const Fields *F, int kface)
{
    int k = kface;
    double da = G->zf[k] - G->zc[k - 1], db = G->zc[k] - G->zf[k];
    double s = 0, w = 0;
    int kl = (G->lumped_k[k - 1] >= 0) ? k - 1 : (G->lumped_k[k] >= 0 ? k : -1);
    for (int j = 1; j <= G->Nr; j++)
        for (int i = 1; i <= G->Ntl; i++) {
            double a = G->rc[j] * G->drf[j];
            double Ts;
            if (kl >= 0) Ts = A(F->T, i, j, kl);
            else if (!G->hetero) Ts = (A(F->T, i, j, k - 1) / da + A(F->T, i, j, k) / db) / (1.0 / da + 1.0 / db);
            else {          /* flux-continuous face temperature with different conductivities */
                double ga = G->lam[k - 1] / da, gb = G->lam[k] / db;
                Ts = (ga * A(F->T, i, j, k - 1) + gb * A(F->T, i, j, k)) / (ga + gb);
            }
            s += a * Ts; w += a;
        }
    double v[2] = { s, w }; if (!G->global) par_sum(v, 2);
    return v[0] / v[1];
}

void horizontal_mean_T(const Grid *G, const Fields *F, double *Tz)
{
    double w = 0;
    for (int j = 1; j <= G->Nr; j++) w += G->rc[j] * G->drf[j] * G->Nt;
    for (int k = 1; k <= G->Nz; k++) {
        double s = 0;
        for (int j = 1; j <= G->Nr; j++)
            for (int i = 1; i <= G->Ntl; i++) s += G->rc[j] * G->drf[j] * A(F->T, i, j, k);
        Tz[k] = s;
    }
    if (!G->global) par_sum(Tz + 1, G->Nz);
    for (int k = 1; k <= G->Nz; k++) Tz[k] /= w;
}

void diag_compute(const Grid *G, const Params *P, const Fields *F, Diag *D)
{
    int Nr = G->Nr, Nz = G->Nz;
    double Tb = T_bottom(P), Tt = T_top(P), Ztop = G->zf[Nz + 1];
    double nh = 0, nc = 0, area = 0;
    double h1b = G->zc[1] - G->zf[1], h2b = G->zc[2] - G->zf[1];
    double h1t = Ztop - G->zc[Nz], h2t = Ztop - G->zc[Nz - 1];
    for (int j = 1; j <= Nr; j++)
        for (int i = 1; i <= G->Ntl; i++) {
            double a = G->rc[j] * G->drf[j];
            nh += -a * dwall(Tb, A(F->T, i, j, 1), A(F->T, i, j, 2), h1b, h2b);
            nc += a * dwall(Tt, A(F->T, i, j, Nz), A(F->T, i, j, Nz - 1), h1t, h2t);
            area += a;
        }
    double v3[3] = { nh, nc, area }; if (!G->global) par_sum(v3, 3);
    D->nu_hot = v3[0] * G->lam[1] / v3[2] / G->qcond;     /* qcond = 1 for a uniform stack without plates */
    D->nu_cold = v3[1] * G->lam[Nz] / v3[2] / G->qcond;
    double uzT = 0, ke = 0, vol = 0, volf = 0;
#pragma omp parallel for collapse(2) reduction(+:uzT, ke, vol, volf)
    for (int k = 1; k <= Nz; k++)
        for (int j = 1; j <= Nr; j++)
            for (int i = 1; i <= G->Ntl; i++) {
                double v = G->rc[j] * G->drf[j] * G->dzf[k];
                double uz = 0.5 * (A(F->uz, i, j, k) + A(F->uz, i, j, k + 1));
                double ut = 0.5 * (A(F->ut, i, j, k) + A(F->ut, i + 1, j, k));
                double ur = 0.5 * ((G->rf[j] > 0 ? A(F->qr, i, j, k) / G->rf[j] : 0.0) + A(F->qr, i, j + 1, k) / G->rf[j + 1]);
                uzT += v * uz * A(F->T, i, j, k) * G->cap[k];     /* convective flux (rho c) u_z T */
                ke += v * 0.5 * (ur * ur + ut * ut + uz * uz);
                vol += v;
                if (G->cell_of_k[k] >= 0) volf += v;
            }
    double v4[4] = { uzT, ke, vol, volf }; if (!G->global) par_sum(v4, 4);
    uzT = v4[0]; ke = v4[1]; vol = v4[2]; volf = v4[3];
    if (!G->hetero) D->nu_vol = 1.0 + sqrt(P->Ra * P->Pr) * uzT / vol;
    else {
        /* volume-averaged total heat flux / conductive flux of the stack:
         * <uz T> - kappa <lambda dT/dz>, the conductive part from the face fluxes (exact discrete sum) */
        double cnd = 0, ar = 0;
        for (int j = 1; j <= Nr; j++)
            for (int i = 1; i <= G->Ntl; i++) {
                double a = G->rc[j] * G->drf[j], s = 0;
                s += (A(F->T, i, j, 1) - Tb) * G->gz[1] * G->dzc[1];
                for (int k = 2; k <= Nz; k++) s += (A(F->T, i, j, k) - A(F->T, i, j, k - 1)) * G->gz[k] * G->dzc[k];
                s += (Tt - A(F->T, i, j, Nz)) * G->gz[Nz + 1] * G->dzc[Nz + 1];
                cnd += a * s; ar += a;
            }
        double v2[2] = { cnd, ar }; if (!G->global) par_sum(v2, 2);
        double mean_lgrad = v2[0] / v2[1] / Ztop;                 /* <lambda dT/dz> over the whole height */
        D->nu_vol = (sqrt(P->Ra * P->Pr) * uzT / vol - mean_lgrad) / G->qcond;
    }
    D->ke = ke / volf;
    D->divmax = max_abs_div(G, F);
    for (int c = 0; c < G->n_cells; c++) {
        int kb = G->kbot[c], kt = G->ktop[c];
        double tb = (c == 0) ? Tb : interface_mean_T(G, F, kb);
        double tt = (c == G->n_cells - 1) ? Tt : interface_mean_T(G, F, kt);
        D->ra_eff[c] = G->cell_ra[c] * (tb - tt);     /* the cell's own fluid, its actual plate temperatures */
    }
}

/* ---- lumped plates: one uniform temperature per plate ----
 * heat capacity per area C = cap e; the plate exchanges heat with the fluid rows next to it
 * through the face conductances and, with a conducting sidewall and wall contact, with the wall:
 *   C dT_p/dt = kappa [ glo <T_below - T_p> + ghi <T_above - T_p> + rim (T_wall - T_p) ]
 * out (every point of the plate row) = right-hand side / C.  Collective. */
void lumped_rhs(const Grid *G, const Params *P, const double *T, double *out)
{
    const double kap = 1.0 / sqrt(P->Ra * P->Pr);
    int np = G->nplate;
    double *v = calloc(2 * np + 1, sizeof(double));
    for (int j = 1; j <= G->Nr; j++) {
        double a = G->rc[j] * G->drf[j];
        for (int i = 1; i <= G->Ntl; i++) v[2 * np] += a;
        for (int p = 0; p < np; p++) {
            int k = G->pk0[p];
            if (k < 1 || G->lumped_k[k] != p) continue;
            for (int i = 1; i <= G->Ntl; i++) {
                double Tp = T[IDX(G, i, j, k)];
                v[2 * p] += a * (T[IDX(G, i, j, k - 1)] - Tp);
                v[2 * p + 1] += a * (T[IDX(G, i, j, k + 1)] - Tp);
            }
        }
    }
    if (!G->global) par_sum(v, 2 * np + 1);
    for (int p = 0; p < np; p++) {
        int k = G->pk0[p];
        if (k < 1 || G->lumped_k[k] != p) continue;
        double Tp = T[IDX(G, 1, 1, k)];
        double r = kap * (G->pglo[p] * v[2 * p] / v[2 * np] + G->pghi[p] * v[2 * p + 1] / v[2 * np]
                          + G->prim[p] * (G->pTw[p] - Tp)) / G->pC[p];
        for (int j = 0; j <= G->Nr + 1; j++)
            for (int i = 0; i <= G->Ntl + 1; i++) out[IDX(G, i, j, k)] = r;
    }
    free(v);
}

/* replace every lumped-plate row by its area mean (initial condition, after regridding).  Collective. */
void lumped_make_uniform(const Grid *G, double *T)
{
    if (!G->has_lumped) return;
    int np = G->nplate;
    double *v = calloc(np + 1, sizeof(double));
    for (int j = 1; j <= G->Nr; j++) {
        double a = G->rc[j] * G->drf[j];
        for (int i = 1; i <= G->Ntl; i++) v[np] += a;
        for (int p = 0; p < np; p++) {
            int k = G->pk0[p];
            if (k < 1 || G->lumped_k[k] != p) continue;
            for (int i = 1; i <= G->Ntl; i++) v[p] += a * T[IDX(G, i, j, k)];
        }
    }
    if (!G->global) par_sum(v, np + 1);
    for (int p = 0; p < np; p++) {
        int k = G->pk0[p];
        if (k < 1 || G->lumped_k[k] != p) continue;
        for (int j = 0; j <= G->Nr + 1; j++)
            for (int i = 0; i <= G->Ntl + 1; i++) T[IDX(G, i, j, k)] = v[p] / v[np];
    }
    free(v);
}

/* area-mean conductive heat flux through z-face k (u_z = 0 there), normalized by the stack's
 * conduction flux; the same discrete flux the solver transmits.  Collective. */
static double face_flux(const Grid *G, const Fields *F, int k)
{
    double s = 0, w = 0, g = G->hetero ? G->gz[k] : 1.0 / G->dzc[k];
    for (int j = 1; j <= G->Nr; j++) {
        double a = G->rc[j] * G->drf[j];
        for (int i = 1; i <= G->Ntl; i++) { s += a * (A(F->T, i, j, k - 1) - A(F->T, i, j, k)) * g; w += a; }
    }
    double v[2] = { s, w }; if (!G->global) par_sum(v, 2);
    return v[0] / v[1] / G->qcond;
}

/* per cell c: T_bottom, T_top (normalized 0..1, area means of its plate/interface faces),
 * q_bottom, q_top (heat flux through those faces / stack conduction flux; cell 1 bottom = Nu_hot,
 * cell N top = Nu_cold), Nu_cell = mean flux / the cell's own conduction flux k_c dT_c / H.
 * out has 5 values per cell.  Collective. */
void cell_fluxes(const Grid *G, const Params *P, const Fields *F, const Diag *D, double *out)
{
    int N = G->n_cells;
    double Tb = T_bottom(P), Tt = T_top(P);
    for (int c = 0; c < N; c++) {
        int kb = G->kbot[c], kt = G->ktop[c];
        double tb = (c == 0) ? Tb : interface_mean_T(G, F, kb);
        double tt = (c == N - 1) ? Tt : interface_mean_T(G, F, kt);
        double qb = (c == 0) ? D->nu_hot : face_flux(G, F, kb);
        double qt = (c == N - 1) ? D->nu_cold : face_flux(G, F, kt);
        double dT = tb - tt;
        out[5 * c + 0] = (tb - Tt) / (Tb - Tt);
        out[5 * c + 1] = (tt - Tt) / (Tb - Tt);
        out[5 * c + 2] = qb;
        out[5 * c + 3] = qt;
        out[5 * c + 4] = dT > 1e-12 ? 0.5 * (qb + qt) * G->qcond / (G->cell_lam[c] * dT) : 0.0;
    }
}

void stab_push(StabHist *S, double t, double nh, double nc)
{
    if (S->n == S->cap) {
        S->cap = S->cap ? 2 * S->cap : 1024;
        S->t = realloc(S->t, S->cap * sizeof(double));
        S->nh = realloc(S->nh, S->cap * sizeof(double));
        S->nc = realloc(S->nc, S->cap * sizeof(double));
    }
    S->t[S->n] = t; S->nh[S->n] = nh; S->nc[S->n] = nc; S->n++;
}

/* Stabilized when, over the last stab_window time units, Nu_hot and Nu_cold each
 * vary by less than stab_tol (relative) and agree within stab_tol (insulating
 * sidewall only; a conducting sidewall leaks heat so they need not agree).
 * Turbulent runs never satisfy this and run until t_end or the wall time. */
int stab_check(const StabHist *S, const Params *P, double t, double *relchange)
{
    *relchange = 1e30;
    if (S->n < 10 || t < P->t_min_stab) return 0;
    if (S->t[S->n - 1] - S->t[0] < P->stab_window) return 0;
    double t0 = t - P->stab_window;
    double hmin = 1e300, hmax = -1e300, cmin = 1e300, cmax = -1e300;
    int cnt = 0;
    for (int q = S->n - 1; q >= 0 && S->t[q] >= t0; q--) {
        hmin = fmin(hmin, S->nh[q]); hmax = fmax(hmax, S->nh[q]);
        cmin = fmin(cmin, S->nc[q]); cmax = fmax(cmax, S->nc[q]);
        cnt++;
    }
    if (cnt < 5) return 0;
    double nh = S->nh[S->n - 1], nc = S->nc[S->n - 1], m = 0.5 * (fabs(nh) + fabs(nc));
    double rel = fmax(hmax - hmin, cmax - cmin) / m;
    *relchange = rel;
    if (rel > P->stab_tol) return 0;
    if (!P->sidewall_conducting && fabs(nh - nc) / m > fmax(P->stab_tol, 1e-3)) return 0;
    return 1;
}
