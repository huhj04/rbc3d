/* operators.c -- spatial discretization (2nd-order, staggered, conservative).
 *
 * Temperature: finite-volume advection-diffusion. The z-column runs through all
 * stacked cells; at an interface face u_z = 0 and the diffusive flux is
 * (T_above - T_below)/(dz_a + dz_b): pointwise continuity of T and of the heat
 * flux with a zero-thickness, non-isothermal interface (no lateral conduction).
 *
 * Momentum: conservative advection in Verzicco-Orlandi form (q_r = r u_r), and
 * viscous term nu lap u = -nu curl(curl u) (valid since div u = 0), with the
 * vorticity evaluated on cell edges.  At no-slip walls (plates, interfaces,
 * sidewall) one-sided wall vorticities are used; at an interface the vorticity
 * seen from the cell below (_b) and above (_a) differ.  On the axis omega_z is
 * obtained from the circulation around the first ring (Stokes theorem).
 */
#include "rbc.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <fftw3.h>

#define A(a, i, j, k) (a)[IDX(G, i, j, k)]

void compute_divergence(const Grid *G, const Fields *F, double *div)
{
#pragma omp parallel for collapse(2) schedule(static)
    for (int k = 1; k <= G->Nz; k++)
        for (int j = 1; j <= G->Nr; j++)
            for (int i = 1; i <= G->Ntl; i++)
                A(div, i, j, k) = (A(F->qr, i, j + 1, k) - A(F->qr, i, j, k)) / (G->rc[j] * G->drf[j])
                                + (A(F->ut, i + 1, j, k) - A(F->ut, i, j, k)) / (G->rc[j] * G->dth)
                                + (A(F->uz, i, j, k + 1) - A(F->uz, i, j, k)) / G->dzf[k];
}

double max_abs_div(const Grid *G, const Fields *F)
{
    compute_divergence(G, F, F->div);
    double m = 0;
#pragma omp parallel for collapse(2) reduction(max:m)
    for (int k = 1; k <= G->Nz; k++)
        for (int j = 1; j <= G->Nr; j++)
            for (int i = 1; i <= G->Ntl; i++) { double v = fabs(A(F->div, i, j, k)); if (v > m) m = v; }
    if (!G->global) par_max(&m, 1);
    return m;
}

/* ---------------------------------------------------------------- scalar */
static void rhs_temperature_hetero(const Grid *G, const Params *P, const Fields *F, double *rT);

void rhs_temperature(const Grid *G, const Params *P, const Fields *F, double *rT)
{
    if (G->hetero) { rhs_temperature_hetero(G, P, F, rT); return; }
    const double kap = 1.0 / sqrt(P->Ra * P->Pr);
    const int Nr = G->Nr, Nz = G->Nz;
    const double Tb = T_bottom(P), Tt = T_top(P);
    const double *T = F->T, *qr = F->qr, *ut = F->ut, *uz = F->uz;
#pragma omp parallel for collapse(2) schedule(static)
    for (int k = 1; k <= Nz; k++)
        for (int j = 1; j <= Nr; j++) {
            double rc = G->rc[j], vr = 1.0 / (rc * G->drf[j]), vt = 1.0 / (rc * G->dth);
            const double lk = G->lam[k], ick = 1.0 / G->cap[k];   /* 1 in the fluid */
            for (int i = 1; i <= G->Ntl; i++) {
                double Tc = A(T, i, j, k);
                /* radial faces j (inner) and j+1 (outer) */
                double Fi = 0, Di = 0, Fo = 0, Do = 0;
                if (j > 1) { Fi = A(qr, i, j, k) * 0.5 * (A(T, i, j - 1, k) + Tc); Di = G->rf[j] * (Tc - A(T, i, j - 1, k)) / G->drc[j]; }
                if (j < Nr) { Fo = A(qr, i, j + 1, k) * 0.5 * (Tc + A(T, i, j + 1, k)); Do = G->rf[j + 1] * (A(T, i, j + 1, k) - Tc) / G->drc[j + 1]; }
                else if (P->sidewall_conducting) Do = G->R * (G->Tside[k] - Tc) / G->drc[Nr + 1];
                double termr = (-(Fo - Fi) + kap * lk * (Do - Di)) * vr;
                /* azimuthal faces i and i+1 */
                double Tm = A(T, i - 1, j, k), Tp = A(T, i + 1, j, k);
                double Fl = A(ut, i, j, k) * 0.5 * (Tm + Tc), Fr = A(ut, i + 1, j, k) * 0.5 * (Tc + Tp);
                double termt = (-(Fr - Fl) + kap * lk * (Tp - 2 * Tc + Tm) / (rc * G->dth)) * vt;
                /* vertical faces k and k+1 */
                double Fb, Db, Ft, Dt;
                if (k == 1) { Fb = 0; Db = (Tc - Tb) / G->dzc[1]; }
                else { Fb = A(uz, i, j, k) * 0.5 * (A(T, i, j, k - 1) + Tc); Db = (Tc - A(T, i, j, k - 1)) / G->dzc[k]; }
                if (k == Nz) { Ft = 0; Dt = (Tt - Tc) / G->dzc[Nz + 1]; }
                else { Ft = A(uz, i, j, k + 1) * 0.5 * (Tc + A(T, i, j, k + 1)); Dt = (A(T, i, j, k + 1) - Tc) / G->dzc[k + 1]; }
                double termz = (-(Ft - Fb) + kap * (Dt - Db)) / G->dzf[k];
                A(rT, i, j, k) = (termr + termt + termz) * ick;
            }
        }
}

/* General stack: per-row conductivity lam and heat capacity cap (fluids and resolved plates),
 * face conductances gz (harmonic means), lumped plates (one uniform temperature each).
 *   cap (dT/dt + u.grad T) = kappa_ref div(lam grad T)
 * Advection is not divided by cap (it is zero inside plates). */
static void rhs_temperature_hetero(const Grid *G, const Params *P, const Fields *F, double *rT)
{
    const double kap = 1.0 / sqrt(P->Ra * P->Pr);
    const int Nr = G->Nr, Nz = G->Nz;
    const double Tb = T_bottom(P), Tt = T_top(P);
    const double *T = F->T, *qr = F->qr, *ut = F->ut, *uz = F->uz;
#pragma omp parallel for collapse(2) schedule(static)
    for (int k = 1; k <= Nz; k++)
        for (int j = 1; j <= Nr; j++) {
            if (G->lumped_k[k] >= 0) { for (int i = 1; i <= G->Ntl; i++) A(rT, i, j, k) = 0.0; continue; }
            double rc = G->rc[j], vr = 1.0 / (rc * G->drf[j]), vt = 1.0 / (rc * G->dth);
            const double lk = G->lam[k], ick = 1.0 / G->cap[k];
            const int split = (G->cap[k] != 1.0 && G->cell_of_k[k] >= 0);   /* fluid with its own heat capacity */
            for (int i = 1; i <= G->Ntl; i++) {
                double Tc = A(T, i, j, k);
                double Fi = 0, Di = 0, Fo = 0, Do = 0;
                if (j > 1) { Fi = A(qr, i, j, k) * 0.5 * (A(T, i, j - 1, k) + Tc); Di = G->rf[j] * (Tc - A(T, i, j - 1, k)) / G->drc[j]; }
                if (j < Nr) { Fo = A(qr, i, j + 1, k) * 0.5 * (Tc + A(T, i, j + 1, k)); Do = G->rf[j + 1] * (A(T, i, j + 1, k) - Tc) / G->drc[j + 1]; }
                else if (P->sidewall_conducting) Do = G->R * (G->Tside[k] - Tc) / G->drc[Nr + 1];
                double Tm = A(T, i - 1, j, k), Tp = A(T, i + 1, j, k);
                double Fl = A(ut, i, j, k) * 0.5 * (Tm + Tc), Fr = A(ut, i + 1, j, k) * 0.5 * (Tc + Tp);
                double Fb, Ft;
                if (k == 1) Fb = 0; else Fb = A(uz, i, j, k) * 0.5 * (A(T, i, j, k - 1) + Tc);
                if (k == Nz) Ft = 0; else Ft = A(uz, i, j, k + 1) * 0.5 * (Tc + A(T, i, j, k + 1));
                double Db = (k == 1) ? (Tc - Tb) * G->gz[1] : (Tc - A(T, i, j, k - 1)) * G->gz[k];
                double Dt = (k == Nz) ? (Tt - Tc) * G->gz[Nz + 1] : (A(T, i, j, k + 1) - Tc) * G->gz[k + 1];
                if (!split) {
                    double termr = (-(Fo - Fi) + kap * lk * (Do - Di)) * vr;
                    double termt = (-(Fr - Fl) + kap * lk * (Tp - 2 * Tc + Tm) / (rc * G->dth)) * vt;
                    double termz = (-(Ft - Fb) + kap * (Dt - Db)) / G->dzf[k];
                    A(rT, i, j, k) = (termr + termt + termz) * ick;
                } else {
                    double adv = -(Fo - Fi) * vr - (Fr - Fl) * vt - (Ft - Fb) / G->dzf[k];
                    double dif = kap * lk * (Do - Di) * vr + kap * lk * (Tp - 2 * Tc + Tm) / (rc * G->dth) * vt
                               + kap * (Dt - Db) / G->dzf[k];
                    A(rT, i, j, k) = adv + dif * ick;
                }
            }
        }
    if (G->has_lumped) lumped_rhs(G, P, T, rT);
}

/* ---------------------------------------------------------------- vorticity */
static void compute_vorticity(const Grid *G, Fields *F)
{
    const int Nr = G->Nr, Nz = G->Nz;
    const double *ut = F->ut, *qr = F->qr, *uz = F->uz;
    double *wra = F->wr_a, *wrb = F->wr_b, *wta = F->wt_a, *wtb = F->wt_b, *wz = F->wz;
#pragma omp parallel for schedule(static)
    for (int k = 1; k <= Nz + 1; k++) {
        int wall = G->zwall[k];
        for (int j = 1; j <= Nr + 1; j++)
            for (int i = 1; i <= G->Ntl; i++) {
                /* omega_r at (theta_f i, r_c j, z_f k) */
                if (j <= Nr) {
                    if (!wall) {
                        double w = (A(uz, i, j, k) - A(uz, i - 1, j, k)) / (G->rc[j] * G->dth)
                                 - (A(ut, i, j, k) - A(ut, i, j, k - 1)) / G->dzc[k];
                        A(wra, i, j, k) = w; A(wrb, i, j, k) = w;
                    } else {
                        A(wra, i, j, k) = (k <= Nz) ? -A(ut, i, j, k) / (G->zc[k] - G->zf[k]) : 0.0;
                        A(wrb, i, j, k) = (k >= 2) ? A(ut, i, j, k - 1) / (G->zf[k] - G->zc[k - 1]) : 0.0;
                    }
                }
                /* omega_theta at (theta_c i, r_f j, z_f k) */
                double wa, wb;
                if (j == 1) { wa = wb = 0.0; }
                else if (j == Nr + 1) {
                    if (!wall) wa = wb = A(uz, i, Nr, k) / G->drc[Nr + 1];
                    else wa = wb = 0.0;
                } else if (!wall) {
                    wa = wb = (A(qr, i, j, k) - A(qr, i, j, k - 1)) / (G->rf[j] * G->dzc[k])
                            - (A(uz, i, j, k) - A(uz, i, j - 1, k)) / G->drc[j];
                } else {
                    wa = (k <= Nz) ? A(qr, i, j, k) / (G->rf[j] * (G->zc[k] - G->zf[k])) : 0.0;
                    wb = (k >= 2) ? -A(qr, i, j, k - 1) / (G->rf[j] * (G->zf[k] - G->zc[k - 1])) : 0.0;
                }
                A(wta, i, j, k) = wa; A(wtb, i, j, k) = wb;
                /* omega_z at (theta_f i, r_f j, z_c k) */
                if (k <= Nz && j >= 2) {
                    double w;
                    if (j <= Nr)
                        w = (G->rc[j] * A(ut, i, j, k) - G->rc[j - 1] * A(ut, i, j - 1, k)) / (G->rf[j] * G->drc[j])
                          - (A(qr, i, j, k) - A(qr, i - 1, j, k)) / (G->rf[j] * G->rf[j] * G->dth);
                    else
                        w = -G->rc[Nr] * A(ut, i, Nr, k) / (G->R * G->drc[Nr + 1]);
                    A(wz, i, j, k) = w;
                }
            }
    }
    /* axis: circulation around the first ring (sum over ALL theta -> reduction) */
    double *circ = calloc(Nz + 2, sizeof(double));
    for (int k = 1; k <= Nz; k++) for (int i = 1; i <= G->Ntl; i++) circ[k] += A(ut, i, 1, k);
    if (!G->global) par_sum(circ, Nz + 2);
    for (int k = 1; k <= Nz; k++) {
        double w = circ[k] * G->dth / (M_PI * G->rc[1]);
        for (int i = 1; i <= G->Ntl; i++) A(wz, i, 1, k) = w;
    }
    free(circ);
    bc_periodic(G, wra); bc_periodic(G, wrb); bc_periodic(G, wz);
    bc_periodic(G, wta); bc_periodic(G, wtb);
}

/* ---------------------------------------------------------------- momentum */
void rhs_momentum(const Grid *G, const Params *P, Fields *F)
{
    const double nu = sqrt(P->Pr / P->Ra);
    const int Nr = G->Nr, Nz = G->Nz;
    compute_vorticity(G, F);
    const double *ut = F->ut, *qr = F->qr, *uz = F->uz, *T = F->T;
    const double *wra = F->wr_a, *wrb = F->wr_b, *wta = F->wt_a, *wtb = F->wt_b, *wz = F->wz;
    double *rut = F->rut, *rqr = F->rqr, *ruz = F->ruz;

#pragma omp parallel for collapse(2) schedule(static)
    for (int k = 1; k <= Nz; k++)
        for (int j = 1; j <= Nr; j++) {
            double rc = G->rc[j];
            for (int i = 1; i <= G->Ntl; i++) {
                /* ---------- u_theta at (theta_f i, r_c j, z_c k) ---------- */
                {
                    double Fi = 0, Fo = 0;
                    if (j > 1) Fi = G->rf[j] * 0.5 * (A(qr, i - 1, j, k) + A(qr, i, j, k)) * 0.5 * (A(ut, i, j - 1, k) + A(ut, i, j, k));
                    if (j < Nr) Fo = G->rf[j + 1] * 0.5 * (A(qr, i - 1, j + 1, k) + A(qr, i, j + 1, k)) * 0.5 * (A(ut, i, j, k) + A(ut, i, j + 1, k));
                    double advr = (Fo - Fi) / (rc * rc * G->drf[j]);
                    double cp = 0.5 * (A(ut, i, j, k) + A(ut, i + 1, j, k)), cm = 0.5 * (A(ut, i - 1, j, k) + A(ut, i, j, k));
                    double advt = (cp * cp - cm * cm) / (rc * G->dth);
                    double Fb = 0, Ft = 0;
                    if (!G->zwall[k]) Fb = 0.5 * (A(uz, i - 1, j, k) + A(uz, i, j, k)) * 0.5 * (A(ut, i, j, k - 1) + A(ut, i, j, k));
                    if (!G->zwall[k + 1]) Ft = 0.5 * (A(uz, i - 1, j, k + 1) + A(uz, i, j, k + 1)) * 0.5 * (A(ut, i, j, k) + A(ut, i, j, k + 1));
                    double advz = (Ft - Fb) / G->dzf[k];
                    double curl = (A(wrb, i, j, k + 1) - A(wra, i, j, k)) / G->dzf[k]
                                - (A(wz, i, j + 1, k) - A(wz, i, j, k)) / G->drf[j];
                    A(rut, i, j, k) = -(advr + advt + advz) - nu * G->nuf[k] * curl;
                }
                /* ---------- q_r at (theta_c i, r_f j, z_c k), j >= 2 ---------- */
                if (j >= 2) {
                    double rf = G->rf[j];
                    double cp = 0.5 * (A(qr, i, j, k) + A(qr, i, j + 1, k)), cm = 0.5 * (A(qr, i, j - 1, k) + A(qr, i, j, k));
                    double advr = (cp * cp / G->rc[j] - cm * cm / G->rc[j - 1]) / G->drc[j];
                    double Fl = 0.5 * (A(ut, i, j - 1, k) + A(ut, i, j, k)) * 0.5 * (A(qr, i - 1, j, k) + A(qr, i, j, k));
                    double Fr = 0.5 * (A(ut, i + 1, j - 1, k) + A(ut, i + 1, j, k)) * 0.5 * (A(qr, i, j, k) + A(qr, i + 1, j, k));
                    double advt = (Fr - Fl) / (rf * G->dth);
                    double Fb = 0, Ft = 0;
                    if (!G->zwall[k]) Fb = 0.5 * (A(uz, i, j - 1, k) + A(uz, i, j, k)) * 0.5 * (A(qr, i, j, k - 1) + A(qr, i, j, k));
                    if (!G->zwall[k + 1]) Ft = 0.5 * (A(uz, i, j - 1, k + 1) + A(uz, i, j, k + 1)) * 0.5 * (A(qr, i, j, k) + A(qr, i, j, k + 1));
                    double advz = (Ft - Fb) / G->dzf[k];
                    double ua = 0.25 * (A(ut, i, j - 1, k) + A(ut, i + 1, j - 1, k) + A(ut, i, j, k) + A(ut, i + 1, j, k));
                    double curl = (A(wz, i + 1, j, k) - A(wz, i, j, k)) / (rf * G->dth)
                                - (A(wtb, i, j, k + 1) - A(wta, i, j, k)) / G->dzf[k];
                    A(rqr, i, j, k) = -(advr + advt + advz) + ua * ua - nu * G->nuf[k] * rf * curl;
                } else A(rqr, i, j, k) = 0.0;
                /* ---------- u_z at (theta_c i, r_c j, z_f k), non-wall faces ---------- */
                if (!G->zwall[k]) {
                    double Fi = 0, Fo = 0;
                    if (j > 1) Fi = 0.5 * (A(qr, i, j, k - 1) + A(qr, i, j, k)) * 0.5 * (A(uz, i, j - 1, k) + A(uz, i, j, k));
                    if (j < Nr) Fo = 0.5 * (A(qr, i, j + 1, k - 1) + A(qr, i, j + 1, k)) * 0.5 * (A(uz, i, j, k) + A(uz, i, j + 1, k));
                    double advr = (Fo - Fi) / (rc * G->drf[j]);
                    double Fl = 0.5 * (A(ut, i, j, k - 1) + A(ut, i, j, k)) * 0.5 * (A(uz, i - 1, j, k) + A(uz, i, j, k));
                    double Fr = 0.5 * (A(ut, i + 1, j, k - 1) + A(ut, i + 1, j, k)) * 0.5 * (A(uz, i, j, k) + A(uz, i + 1, j, k));
                    double advt = (Fr - Fl) / (rc * G->dth);
                    double cp = 0.5 * (A(uz, i, j, k) + A(uz, i, j, k + 1)), cm = 0.5 * (A(uz, i, j, k - 1) + A(uz, i, j, k));
                    double advz = (cp * cp - cm * cm) / G->dzc[k];
                    double curl = (G->rf[j + 1] * A(wta, i, j + 1, k) - G->rf[j] * A(wta, i, j, k)) / (rc * G->drf[j])
                                - (A(wra, i + 1, j, k) - A(wra, i, j, k)) / (rc * G->dth);
                    double wlo = G->zf[k] - G->zc[k - 1], whi = G->zc[k] - G->zf[k];
                    double Tf = (A(T, i, j, k - 1) * whi + A(T, i, j, k) * wlo) / (wlo + whi);
                    A(ruz, i, j, k) = -(advr + advt + advz) - nu * G->nuf[k] * curl + Tf * G->btf[k];
                } else A(ruz, i, j, k) = 0.0;
            }
        }
    if (G->has_solid)                 /* no momentum inside solid plates */
#pragma omp parallel for schedule(static)
        for (int k = 1; k <= Nz; k++)
            if (G->cell_of_k[k] < 0)
                for (int j = 0; j <= Nr + 1; j++)
                    for (int i = 0; i <= G->Ntl + 1; i++) { A(rut, i, j, k) = 0.0; A(rqr, i, j, k) = 0.0; }
}


/* ---------------------------------------------------------------- axis filter
 * Near the axis the azimuthal spacing r*dtheta becomes tiny and limits dt.
 * Modes m > m_max(j) are removed from the tendencies on rings where the arc
 * spacing is below the radial spacing of the first ring.  stagger_r = 1 for
 * fields living on r-faces (q_r). */
static RBC_TLS fftw_plan fp = NULL, bp = NULL;
static RBC_TLS int fNt = 0;

int axis_filter_mmax(const Grid *G, double r)
{
    int m = (int)ceil(M_PI * r / G->drf[1]);
    if (m < 2) m = 2;
    return m;
}

typedef struct { const Grid *G; int stagger_r; } FiltCtx;

static void filter_line(double *line, int n, int j, void *vctx)
{
    FiltCtx *c = vctx; const Grid *G = c->G;
    double r = c->stagger_r ? G->rf[j] : G->rc[j];
    if (r <= 0) return;
    int Nm = n / 2 + 1, mm = axis_filter_mmax(G, r);
    if (mm >= Nm - 1) return;
    /* per-thread work buffers, allocated once (aligned for FFTW) */
    static _Thread_local fftw_complex *out = NULL; static _Thread_local double *in = NULL; static _Thread_local int nb = 0;
    if (nb != n) { if (in) { fftw_free(in); fftw_free(out); } in = fftw_malloc(sizeof(double) * n); out = fftw_malloc(sizeof(fftw_complex) * Nm); nb = n; }
    memcpy(in, line, sizeof(double) * n);
    fftw_execute_dft_r2c(fp, in, out);
    for (int m = mm + 1; m < Nm; m++) out[m][0] = out[m][1] = 0.0;
    fftw_execute_dft_c2r(bp, out, in);
    for (int i = 0; i < n; i++) line[i] = in[i] / n;
}

void axis_filter(const Grid *G, double *a, int stagger_r)
{
    int Nt = G->Nt, Nm = Nt / 2 + 1;
    if (!fp || fNt != Nt) {
        double *in = fftw_malloc(sizeof(double) * Nt); fftw_complex *out = fftw_malloc(sizeof(fftw_complex) * Nm);
        par_lock();
        fp = fftw_plan_dft_r2c_1d(Nt, in, out, FFTW_ESTIMATE);
        bp = fftw_plan_dft_c2r_1d(Nt, out, in, FFTW_ESTIMATE);
        par_unlock();
        fftw_free(in); fftw_free(out); fNt = Nt;
    }
    int jmax = 0;
    for (int j = 1; j <= G->Nr; j++) {
        double r = stagger_r ? G->rf[j] : G->rc[j];
        if (axis_filter_mmax(G, r) < Nm - 1) jmax = j;
    }
    if (jmax == 0) return;
    FiltCtx c = { G, stagger_r };
    par_theta_lines(G, a, jmax, filter_line, &c);
}
