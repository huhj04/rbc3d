/* fields.c -- allocation, initial condition, boundary values. */
#include "rbc.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

double T_bottom(const Params *P) { return 0.5 * P->n_cells; }
double T_top(const Params *P) { return -0.5 * P->n_cells; }
/* pure-conduction temperature at height z: piecewise linear through the stack, slope q / k in
 * each layer (cells: fluid conductivity; resolved plates: plate conductivity; lumped plates are
 * isothermal; ideal thin interfaces have no thickness).  Without plates and with one fluid it is
 * the plain linear profile T_bottom - z. */
double T_conduction(const Params *P, double z)
{
    int N = P->n_cells, plates = 0, fluids = 0;
    for (int p = 0; p < N - 1; p++) if (P->interface_thickness[p] > 0) plates = 1;
    for (int c = 0; c < N; c++)
        if (P->fluid_conductivity_ratio[c] != 1.0) fluids = 1;
    if (!plates && !fluids) return 0.5 * N - z;
    double res = 0.0;
    for (int c = 0; c < N; c++) res += 1.0 / P->fluid_conductivity_ratio[c];
    for (int p = 0; p < N - 1; p++)
        if (P->interface_model[p] == 0 && P->interface_thickness[p] > 0) res += P->interface_thickness[p] / P->interface_conductivity_ratio[p];
    /* the original expression when every plate is the same resolved plate and the fluid is uniform */
    int same = !fluids;
    for (int p = 0; p < N - 1; p++)
        if (P->interface_model[p] != 0 || P->interface_thickness[p] != P->interface_thickness[0] ||
            P->interface_conductivity_ratio[p] != P->interface_conductivity_ratio[0]) same = 0;
    double q = same ? N / (N + (N - 1) * P->interface_thickness[0] / P->interface_conductivity_ratio[0]) : N / res;
    double T = 0.5 * N, z0 = 0.0;
    for (int c = 0; c < N; c++) {
        double lc = P->fluid_conductivity_ratio[c];
        if (z <= z0 + 1.0) return T - q * (z - z0) / lc;
        T -= q * 1.0 / lc; z0 += 1.0;
        if (c < N - 1) {
            double e = P->interface_thickness[c], lam = P->interface_conductivity_ratio[c];
            if (P->interface_model[c] == 1) {           /* lumped: isothermal through its thickness */
                if (z <= z0 + e) return T;
                z0 += e;
            } else if (e > 0) {
                if (z <= z0 + e) return T - q * (z - z0) / lam;
                T -= q * e / lam; z0 += e;
            }
        }
    }
    return -0.5 * N;
}
/* conducting sidewall: the wall carries the conduction profile (linear without solid plates) */
double T_sidewall(const Params *P, double z) { return T_conduction(P, z); }

static double *alloc0(size_t n) { double *a = calloc(n, sizeof(double)); if (!a) { fprintf(stderr, "out of memory\n"); exit(1); } return a; }

void fields_alloc(Fields *F, const Grid *G)
{
    size_t n = (size_t)G->nx * G->ny * G->nz;
    F->n = n;
    double **all[] = { &F->ut, &F->qr, &F->uz, &F->T, &F->p, &F->rut, &F->rqr, &F->ruz, &F->rT,
                       &F->out, &F->oqr, &F->ouz, &F->oT, &F->div, &F->phi,
                       &F->wr_a, &F->wr_b, &F->wt_a, &F->wt_b, &F->wz };
    for (size_t q = 0; q < sizeof(all) / sizeof(all[0]); q++) *all[q] = alloc0(n);
}

void fields_free(Fields *F)
{
    double *all[] = { F->ut, F->qr, F->uz, F->T, F->p, F->rut, F->rqr, F->ruz, F->rT,
                      F->out, F->oqr, F->ouz, F->oT, F->div, F->phi,
                      F->wr_a, F->wr_b, F->wt_a, F->wt_b, F->wz };
    for (size_t q = 0; q < sizeof(all) / sizeof(all[0]); q++) free(all[q]);
}

void bc_periodic(const Grid *G, double *a) { halo_theta(G, a); }

void bc_velocity(const Grid *G, Fields *F)
{
    int Nr = G->Nr, Nz = G->Nz;
#pragma omp parallel for collapse(2) schedule(static)
    for (int k = 0; k <= Nz + 1; k++)
        for (int i = 0; i <= G->Ntl + 1; i++) {
            F->qr[IDX(G, i, 1, k)] = 0.0;        /* axis: q_r = r u_r = 0 */
            F->qr[IDX(G, i, Nr + 1, k)] = 0.0;   /* sidewall: no penetration */
        }
    if (G->has_solid)                      /* no flow inside the solid plates */
#pragma omp parallel for schedule(static)
        for (int k = 1; k <= Nz; k++)
            if (G->cell_of_k[k] < 0)
                for (int j = 0; j <= Nr + 1; j++)
                    for (int i = 0; i <= G->Ntl + 1; i++) { F->ut[IDX(G, i, j, k)] = 0.0; F->qr[IDX(G, i, j, k)] = 0.0; }
#pragma omp parallel for schedule(static)
    for (int k = 1; k <= Nz + 1; k++)
        if (G->zwall[k])
            for (int j = 0; j <= Nr + 1; j++)
                for (int i = 0; i <= G->Ntl + 1; i++) F->uz[IDX(G, i, j, k)] = 0.0;  /* plates + interfaces */
    bc_periodic(G, F->ut); bc_periodic(G, F->qr); bc_periodic(G, F->uz);
}

void bc_temperature(const Grid *G, const Params *P, double *T)
{
    (void)P;
    bc_periodic(G, T);
}

/* reproducible noise from a hash of the GLOBAL point index, so the initial
 * condition does not depend on the number of ranks */
static double urand_at(unsigned long long seed, long long gidx)
{
    unsigned long long x = seed * 0x9E3779B97F4A7C15ULL + (unsigned long long)gidx * 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ULL; x ^= x >> 27; x *= 0x94D049BB133111EBULL; x ^= x >> 31;
    return ((x >> 11) * (1.0 / 9007199254740992.0)) - 0.5;
}

void fields_init(Fields *F, const Grid *G, const Params *P)
{
    for (size_t q = 0; q < F->n; q++) { F->ut[q] = F->qr[q] = F->uz[q] = F->p[q] = 0.0; }
    for (int k = 1; k <= G->Nz; k++) {
        int c = G->cell_of_k[k];
        double env = 0.0;                                      /* no perturbation inside solid plates */
        if (c >= 0) env = sin(M_PI * (G->zc[k] - G->zf[G->kbot[c]]));   /* local height in the cell */
        for (int j = 1; j <= G->Nr; j++)
            for (int i = 1; i <= G->Ntl; i++) {
                double th = (G->ioff + i - 0.5) * G->dth, x = G->rc[j] / (G->R > 0 ? G->R : 1);
                /* random noise plus a weak m=1 tilt so convection starts quickly */
                long long gid = ((long long)k * (G->Nr + 2) + j) * (G->Nt + 2) + G->ioff + i;
                double pert = P->init_noise * (urand_at(P->seed, gid) + 0.5 * x * cos(th)) * env;
                F->T[IDX(G, i, j, k)] = T_conduction(P, G->zc[k]) + pert;
            }
    }
    lumped_make_uniform(G, F->T);
    bc_temperature(G, P, F->T);
    bc_velocity(G, F);
}
