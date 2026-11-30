/* grid.c -- stretched cylindrical grid for a stack of cells (same geometry; fluids and
 * interface plates may differ per cell / interface).
 * z: tanh clustering at BOTH ends of every cell (plates and interfaces).
 * r: tanh clustering toward the sidewall r = R (coarse near the axis).
 * theta: uniform (required by the FFT pressure solver).
 * AMR hook: every operator reads spacings only through this struct, so a
 * future regridding step only has to rebuild Grid and interpolate fields. */
#include "rbc.h"
#include <stdlib.h>
#include <math.h>

double cluster_map(double xi, double a)
{
    if (a < 1e-8) return xi;
    return 0.5 * (1.0 + tanh(a * (2.0 * xi - 1.0)) / tanh(a));
}

static double side_map(double xi, double b)
{
    if (b < 1e-8) return xi;
    return tanh(b * xi) / tanh(b);
}

void grid_build(Grid *G, const Params *P, int global)
{
    G->Nt = P->Nt * P->refine;
    G->global = global || par_size() == 1;
    if (G->global) { G->Ntl = G->Nt; G->ioff = 0; }
    else par_block(G->Nt, par_size(), par_rank(), &G->Ntl, &G->ioff);
    G->Nr = P->Nr * P->refine;
    G->Nz_cell = P->Nz_cell[0] * P->refine;
    G->n_cells = P->n_cells;
    G->nplate = P->n_cells - 1;
    G->Nz = params_total_nz(P);
    G->nx = G->Ntl + 2; G->ny = G->Nr + 2; G->nz = G->Nz + 2;
    G->R = 0.5 * P->aspect;
    G->dth = 2.0 * M_PI / G->Nt;

    int Nr = G->Nr, Nz = G->Nz, np = G->nplate > 0 ? G->nplate : 1;
    G->rc = calloc(Nr + 2, sizeof(double)); G->rf = calloc(Nr + 2, sizeof(double));
    G->drf = calloc(Nr + 2, sizeof(double)); G->drc = calloc(Nr + 2, sizeof(double));
    G->zc = calloc(Nz + 2, sizeof(double)); G->zf = calloc(Nz + 2, sizeof(double));
    G->dzf = calloc(Nz + 2, sizeof(double)); G->dzc = calloc(Nz + 2, sizeof(double));
    G->zwall = calloc(Nz + 2, sizeof(int)); G->cell_of_k = calloc(Nz + 2, sizeof(int));
    G->lam = calloc(Nz + 2, sizeof(double)); G->cap = calloc(Nz + 2, sizeof(double));
    G->nuf = calloc(Nz + 2, sizeof(double)); G->btf = calloc(Nz + 2, sizeof(double));
    G->Tside = calloc(Nz + 2, sizeof(double)); G->lumped_k = malloc((Nz + 2) * sizeof(int));
    G->kbot = calloc(G->n_cells, sizeof(int)); G->ktop = calloc(G->n_cells, sizeof(int));
    G->pk0 = calloc(np, sizeof(int)); G->pk1 = calloc(np, sizeof(int));
    G->pC = calloc(np, sizeof(double)); G->pglo = calloc(np, sizeof(double)); G->pghi = calloc(np, sizeof(double));
    G->prim = calloc(np, sizeof(double)); G->pTw = calloc(np, sizeof(double));
    G->cell_lam = calloc(G->n_cells, sizeof(double)); G->cell_ra = calloc(G->n_cells, sizeof(double));
    G->cell_pr = calloc(G->n_cells, sizeof(double));
    for (int k = 0; k < Nz + 2; k++) G->lumped_k[k] = -1;

    for (int j = 1; j <= Nr + 1; j++) G->rf[j] = G->R * side_map((double)(j - 1) / Nr, P->r_cluster);
    G->rf[1] = 0.0; G->rf[Nr + 1] = G->R;
    for (int j = 1; j <= Nr; j++) { G->rc[j] = 0.5 * (G->rf[j] + G->rf[j + 1]); G->drf[j] = G->rf[j + 1] - G->rf[j]; }
    G->drc[1] = G->rc[1];
    for (int j = 2; j <= Nr; j++) G->drc[j] = G->rc[j] - G->rc[j - 1];
    G->drc[Nr + 1] = G->R - G->rc[Nr];

    /* fluids: ratios to the reference fluid (Ra, Pr) */
    int fluids_uniform = 1;
    for (int c = 0; c < G->n_cells; c++) {
        double rn = P->fluid_viscosity_ratio[c], rk = P->fluid_diffusivity_ratio[c];
        double rb = P->fluid_expansion_ratio[c], rl = P->fluid_conductivity_ratio[c];
        if (rn != 1.0 || rk != 1.0 || rb != 1.0 || rl != 1.0) fluids_uniform = 0;
        G->cell_lam[c] = rl;
        G->cell_ra[c] = P->Ra * rb / (rn * rk);
        G->cell_pr[c] = P->Pr * rn / rk;
    }

    /* z: fluid cell 0, [plate 0], fluid cell 1, [plate 1], ...  (one continuous column).
     * Resolved plate: interface_points rows; lumped plate: one row; ideal thin interface: none. */
    int kf = 1, any_rows = 0;
    double z0 = 0.0;
    G->has_lumped = 0;
    for (int c = 0; c < G->n_cells; c++) {
        int nzc = P->Nz_cell[c] * P->refine;
        double rl = P->fluid_conductivity_ratio[c], rcap = rl / P->fluid_diffusivity_ratio[c];
        G->kbot[c] = kf;
        for (int kl = 0; kl <= nzc; kl++) G->zf[kf + kl] = z0 + cluster_map((double)kl / nzc, P->z_cluster);
        for (int kl = 0; kl < nzc; kl++) {
            int k = kf + kl;
            G->cell_of_k[k] = c;
            G->lam[k] = fluids_uniform ? 1.0 : rl; G->cap[k] = fluids_uniform ? 1.0 : rcap;
            G->nuf[k] = P->fluid_viscosity_ratio[c]; G->btf[k] = P->fluid_expansion_ratio[c];
        }
        kf += nzc; z0 += 1.0;
        G->ktop[c] = kf;
        if (c < G->n_cells - 1) {
            int p = c, lumped = P->interface_model[p] == 1;
            double e = P->interface_thickness[p];
            int nzs = lumped ? 1 : (e > 0 ? P->interface_points[p] * P->refine : 0);
            G->pk0[p] = kf; G->pk1[p] = kf + nzs - 1;
            for (int kl = 1; kl <= nzs; kl++) G->zf[kf + kl] = z0 + e * kl / nzs;
            for (int kl = 0; kl < nzs; kl++) {
                int k = kf + kl;
                G->cell_of_k[k] = -1;
                G->lam[k] = lumped ? 0.0 : P->interface_conductivity_ratio[p];   /* lumped: no conduction inside */
                G->cap[k] = P->interface_capacity_ratio[p];
                if (lumped) G->lumped_k[k] = p;
            }
            if (nzs > 0) any_rows = 1;
            if (lumped) {
                G->has_lumped = 1;
                G->pC[p] = P->interface_capacity_ratio[p] * e;
            }
            kf += nzs; z0 += e;
        }
    }
    G->has_solid = any_rows;
    G->hetero = any_rows || !fluids_uniform;
    G->Ztop = G->zf[Nz + 1];
    for (int k = 1; k <= Nz; k++) {
        G->zc[k] = 0.5 * (G->zf[k] + G->zf[k + 1]);
        G->dzf[k] = G->zf[k + 1] - G->zf[k];
    }
    G->dzc[1] = G->zc[1] - G->zf[1];
    for (int k = 2; k <= Nz; k++) G->dzc[k] = G->zc[k] - G->zc[k - 1];
    G->dzc[Nz + 1] = G->zf[Nz + 1] - G->zc[Nz];
    for (int c = 0; c < G->n_cells; c++) { G->zwall[G->kbot[c]] = 1; G->zwall[G->ktop[c]] = 1; }
    for (int k = 1; k <= Nz; k++) if (G->cell_of_k[k] < 0) { G->zwall[k] = 1; G->zwall[k + 1] = 1; }
    /* face conductances: harmonic mean of the two half cells; a lumped plate has no internal
     * resistance, so its half is left out */
    G->gz = calloc(Nz + 2, sizeof(double));
    for (int k = 2; k <= Nz; k++) {
        double rlo = (G->lumped_k[k - 1] >= 0) ? 0.0 : (G->zf[k] - G->zc[k - 1]) / G->lam[k - 1];
        double rhi = (G->lumped_k[k] >= 0) ? 0.0 : (G->zc[k] - G->zf[k]) / G->lam[k];
        G->gz[k] = 1.0 / (rlo + rhi);
    }
    G->gz[1] = G->lam[1] / G->dzc[1];
    G->gz[Nz + 1] = G->lam[Nz] / G->dzc[Nz + 1];
    /* conductive heat flux of the whole stack: dT_total = N over the total resistance */
    {
        int N = G->n_cells, same = 1;
        for (int p = 1; p < G->nplate; p++)
            if (P->interface_model[p] != P->interface_model[0] || P->interface_thickness[p] != P->interface_thickness[0] ||
                P->interface_conductivity_ratio[p] != P->interface_conductivity_ratio[0]) same = 0;
        if (fluids_uniform && same && G->nplate > 0 && P->interface_model[0] == 0) {   /* original expression */
            double e = P->interface_thickness[0];
            G->qcond = N / (N + (e > 0 ? (N - 1) * e / P->interface_conductivity_ratio[0] : 0.0));
        } else {
            double res = 0.0;
            for (int c = 0; c < N; c++) res += 1.0 / P->fluid_conductivity_ratio[c];
            for (int p = 0; p < G->nplate; p++)
                if (P->interface_model[p] == 0 && P->interface_thickness[p] > 0)
                    res += P->interface_thickness[p] / P->interface_conductivity_ratio[p];
            G->qcond = N / res;
        }
    }
    /* per-row coefficients used by the implicit operators */
    G->cmaxT = 1.0; G->nufmax = 1.0;
    for (int k = 1; k <= Nz; k++) {
        if (G->lumped_k[k] >= 0) continue;
        G->cmaxT = fmax(G->cmaxT, G->lam[k] / G->cap[k]);
        if (G->cell_of_k[k] >= 0) G->nufmax = fmax(G->nufmax, G->nuf[k]);
    }
    for (int k = 0; k <= Nz + 1; k++) G->Tside[k] = T_sidewall(P, G->zc[k]);
    /* lumped plates: conductances to the fluid on both sides, rim exchange with a conducting wall
     * (same discrete form as a resolved plate's rim cell: lam / drc over the rim area 2 pi R e,
     * per plate area pi R^2) */
    for (int p = 0; p < G->nplate; p++) {
        if (P->interface_model[p] != 1) continue;
        int k = G->pk0[p];
        G->pglo[p] = G->gz[k]; G->pghi[p] = G->gz[k + 1];
        G->pTw[p] = T_sidewall(P, G->zc[k]);
        G->prim[p] = (P->sidewall_conducting && P->interface_wall_contact[p])
                   ? P->interface_conductivity_ratio[p] * 2.0 * P->interface_thickness[p] / (G->R * G->drc[Nr + 1]) : 0.0;
    }
}

void grid_free(Grid *G)
{
    free(G->rc); free(G->rf); free(G->drf); free(G->drc);
    free(G->zc); free(G->zf); free(G->dzf); free(G->dzc);
    free(G->zwall); free(G->cell_of_k); free(G->lam); free(G->cap); free(G->gz); free(G->kbot); free(G->ktop);
    free(G->nuf); free(G->btf); free(G->Tside); free(G->lumped_k); free(G->pk0); free(G->pk1);
    free(G->pC); free(G->pglo); free(G->pghi); free(G->prim); free(G->pTw);
    free(G->cell_lam); free(G->cell_ra); free(G->cell_pr);
}
