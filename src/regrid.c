/* regrid.c -- restart a run on a different (e.g. refined) grid: the checkpoint
 * fields are linearly interpolated, at their own staggered locations, onto the
 * new grid, then projected to be divergence-free.  This is also the first step
 * of the adaptive-refinement path (restart-time regridding, see scripts/adapt_grid.py). */
#include "rbc.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* linear interpolation weights on a monotone array x[lo..hi] (clamped) */
static void locate(const double *x, int lo, int hi, double v, int *i0, double *w)
{
    if (v <= x[lo]) { *i0 = lo; *w = 0; return; }
    if (v >= x[hi]) { *i0 = hi - 1; *w = 1; return; }
    int a = lo, b = hi;
    while (b - a > 1) { int m = (a + b) / 2; if (x[m] <= v) a = m; else b = m; }
    *i0 = a; *w = (v - x[a]) / (x[a + 1] - x[a]);
}

/* sr/sz: 0 = centers, 1 = faces; st: 0 = theta centers, 1 = theta faces */
static void interp(const Grid *Go, const double *a, const Grid *Gn, double *b, int st, int sr, int sz)
{
    const double *ro = sr ? Go->rf : Go->rc, *rn = sr ? Gn->rf : Gn->rc;
    const double *zo = sz ? Go->zf : Go->zc, *zn = sz ? Gn->zf : Gn->zc;
    int rhi = sr ? Go->Nr + 1 : Go->Nr, zhi = sz ? Go->Nz + 1 : Go->Nz;
    int rnh = sr ? Gn->Nr + 1 : Gn->Nr, znh = sz ? Gn->Nz + 1 : Gn->Nz;
#pragma omp parallel for collapse(2) schedule(static)
    for (int k = 1; k <= znh; k++)
        for (int j = 1; j <= rnh; j++) {
            int k0, j0; double wz, wr;
            locate(zo, 1, zhi, zn[k], &k0, &wz);
            locate(ro, 1, rhi, rn[j], &j0, &wr);
            for (int i = 1; i <= Gn->Ntl; i++) {
                double th = (i - (st ? 1.0 : 0.5)) * Gn->dth;           /* new location */
                double s = th / Go->dth + (st ? 1.0 : 0.5);            /* old fractional index */
                int i0 = (int)floor(s); double wt = s - i0;
                int ia = ((i0 - 1) % Go->Nt + Go->Nt) % Go->Nt + 1, ib = ia % Go->Nt + 1;
                double v = 0;
                for (int dk = 0; dk < 2; dk++) for (int dj = 0; dj < 2; dj++) {
                    double w = (dk ? wz : 1 - wz) * (dj ? wr : 1 - wr);
                    if (w == 0) continue;
                    v += w * ((1 - wt) * a[IDX(Go, ia, j0 + dj, k0 + dk)] + wt * a[IDX(Go, ib, j0 + dj, k0 + dk)]);
                }
                b[IDX(Gn, i, j, k)] = v;
            }
        }
}

int regrid_from_checkpoint(const Grid *Gn, const Params *Pn, Fields *Fn, const char *dir,
                           double *t, long *step, double *dt, StabHist *S)
{
    char fn[1300], line[512];
    snprintf(fn, sizeof fn, "%s/meta.txt", dir);
    FILE *f = fopen(fn, "r"); if (!f) return -1;
    int nt = 0, nr = 0, nz = 0;
    while (fgets(line, sizeof line, f)) {
        sscanf(line, "Nt_total = %d", &nt); sscanf(line, "Nr_total = %d", &nr); sscanf(line, "Nz_total = %d", &nz);
    }
    fclose(f);
    /* the parameters the checkpoint was written with (keys missing in older checkpoints keep
     * their defaults, which are the old behaviour) */
    Params Po; params_defaults(&Po);
    if (params_read_meta(&Po, fn) || params_finalize(&Po, stderr)) { fprintf(stderr, "regrid: cannot read %s\n", fn); return -1; }
    int same = Po.n_cells == Pn->n_cells && fabs(Po.aspect - Pn->aspect) <= 1e-12;
    for (int p = 0; same && p < Pn->n_cells - 1; p++)
        if (Po.interface_model[p] != Pn->interface_model[p] || fabs(Po.interface_thickness[p] - Pn->interface_thickness[p]) > 1e-12) same = 0;
    if (!same) {
        fprintf(stderr, "regrid: n_cells, aspect_ratio and the interface models and thicknesses must match the checkpoint\n"); return -4;
    }
    /* checkpoint grid sizes: the recorded totals (refine already applied) */
    Po.Nt = nt / (Po.refine > 0 ? Po.refine : 1); Po.Nr = nr / (Po.refine > 0 ? Po.refine : 1);
    if (Po.Nt * Po.refine != nt || Po.Nr * Po.refine != nr || params_total_nz(&Po) != nz) {
        /* older layouts: fall back to the totals with refine = 1 and uniform cells */
        int nzs = 0;
        for (int p = 0; p < Po.n_cells - 1; p++)
            nzs += Po.interface_model[p] ? 1 : (Po.interface_thickness[p] > 0 ? Po.interface_points[p] * Po.refine : 0);
        for (int p = 0; p < Po.n_cells - 1; p++) if (!Po.interface_model[p]) Po.interface_points[p] *= Po.refine;
        Po.refine = 1; Po.Nt = nt; Po.Nr = nr;
        for (int c = 0; c < Po.n_cells; c++) Po.Nz_cell[c] = (nz - nzs) / Po.n_cells;
        if (params_total_nz(&Po) != nz) { fprintf(stderr, "regrid: cannot reconstruct the checkpoint grid\n"); return -1; }
    }
    Grid Go; grid_build(&Go, &Po, 1);
    Fields Fo; fields_alloc(&Fo, &Go);
    int e = checkpoint_read_global(&Go, &Fo, t, step, dt, S, dir);
    if (e) { fields_free(&Fo); grid_free(&Go); return e; }
    bc_periodic(&Go, Fo.T); bc_periodic(&Go, Fo.p); bc_velocity(&Go, &Fo);
    interp(&Go, Fo.T, Gn, Fn->T, 0, 0, 0);
    interp(&Go, Fo.p, Gn, Fn->p, 0, 0, 0);
    interp(&Go, Fo.ut, Gn, Fn->ut, 1, 0, 0);
    interp(&Go, Fo.qr, Gn, Fn->qr, 0, 1, 0);
    interp(&Go, Fo.uz, Gn, Fn->uz, 0, 0, 1);
    fields_free(&Fo); grid_free(&Go);
    bc_temperature(Gn, Pn, Fn->T); bc_periodic(Gn, Fn->p); bc_velocity(Gn, Fn);
    *dt = Pn->dt_init;
    return 0;
}

/* make the interpolated velocity divergence-free (call after poisson_init) */
void project_velocity(const Grid *G, Fields *F)
{
    compute_divergence(G, F, F->phi);
    poisson_solve(G, F->phi); bc_periodic(G, F->phi);
    for (int k = 1; k <= G->Nz; k++) for (int j = 1; j <= G->Nr; j++) for (int i = 1; i <= G->Ntl; i++) {
        double ph = F->phi[IDX(G, i, j, k)];
        F->ut[IDX(G, i, j, k)] -= (ph - F->phi[IDX(G, i - 1, j, k)]) / (G->rc[j] * G->dth);
        if (j >= 2) F->qr[IDX(G, i, j, k)] -= G->rf[j] * (ph - F->phi[IDX(G, i, j - 1, k)]) / G->drc[j];
        if (!G->zwall[k]) F->uz[IDX(G, i, j, k)] -= (ph - F->phi[IDX(G, i, j, k - 1)]) / G->dzc[k];
    }
    bc_velocity(G, F);
}
