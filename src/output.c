/* output.c -- profiles, xz slice through the axis, 3D snapshots for VisIt.
 * 3D snapshots: legacy VTK STRUCTURED_GRID (binary), which VisIt reads
 * natively; optional HDF5 + XDMF snapshots (snapshot_hdf5 = 1, build with HDF5=1). */
#include "rbc.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/stat.h>
#include <errno.h>

#define A(a, i, j, k) (a)[IDX(G, i, j, k)]

/* Output temperature is normalized: 1 = bottom plate, 0 = top plate (of the whole
 * stack).  The solver works internally with T in units of DeltaT_total/N, centred
 * on 0; this converts at output time only. */
static double Tnorm(const Params *P, double T) { return (T - T_top(P)) / (T_bottom(P) - T_top(P)); }

void ensure_dir(const char *path)
{
    char tmp[1024];
    snprintf(tmp, sizeof tmp, "%s", path);
    for (char *p = tmp + 1; *p; p++)
        if (*p == '/') { *p = 0; mkdir(tmp, 0755); *p = '/'; }
    mkdir(tmp, 0755);
}

void output_profile(const Grid *G, const Params *P, const Fields *F, double t, const char *tag)
{
    char dir[1024], fn[1200];
    double *Tz = malloc((G->Nz + 2) * sizeof(double)), *Ti = calloc(G->Nz + 2, sizeof(double));
    horizontal_mean_T(G, F, Tz);                       /* collective */
    for (int k = 2; k <= G->Nz; k++) if (G->zwall[k]) Ti[k] = interface_mean_T(G, F, k);  /* collective */
    if (par_rank() != 0) { free(Tz); free(Ti); return; }
    snprintf(dir, sizeof dir, "%s/profiles", P->run_dir); ensure_dir(dir);
    snprintf(fn, sizeof fn, "%s/Tz_%s.dat", dir, tag);
    FILE *f = fopen(fn, "w"); if (!f) { free(Tz); free(Ti); return; }
    fprintf(f, "# horizontally averaged temperature (instantaneous) at t = %.8g\n", t);
    fprintf(f, "# Ra = %g Pr = %g Gamma = %g n_cells = %d sidewall = %s\n", P->Ra, P->Pr, P->aspect, P->n_cells,
            P->sidewall_conducting ? "conducting" : "insulating");
    fprintf(f, "# z  <T>_A   (T normalized: 1 = bottom plate, 0 = top plate; plates/interfaces included as extra rows)\n");
    fprintf(f, "# z_top = %.10g plate_thickness = %.10g plate_conductivity = %.10g\n", G->Ztop,
            G->has_solid ? P->interface_thickness[0] : 0.0, P->interface_conductivity_ratio[0]);
    fprintf(f, "# interfaces (z_bottom z_top of each, bottom to top):");
    for (int c = 0; c + 1 < G->n_cells; c++) fprintf(f, " %.10g %.10g", G->zf[G->ktop[c]], G->zf[G->kbot[c + 1]]);
    fprintf(f, "\n");
    fprintf(f, "%.10e %.10e\n", 0.0, 1.0);
    for (int k = 1; k <= G->Nz; k++) {
        if (k > 1 && G->zwall[k]) fprintf(f, "%.10e %.10e\n", G->zf[k], Tnorm(P, Ti[k]));
        fprintf(f, "%.10e %.10e\n", G->zc[k], Tnorm(P, Tz[k]));
    }
    fprintf(f, "%.10e %.10e\n", G->zf[G->Nz + 1], 0.0);
    fclose(f); free(Tz); free(Ti);
}

static void put_be_float(FILE *f, float v)
{
    unsigned char b[4], o[4];
    memcpy(b, &v, 4);
    o[0] = b[3]; o[1] = b[2]; o[2] = b[1]; o[3] = b[0];   /* little -> big endian */
    fwrite(o, 1, 4, f);
}

/* Streaming output: every rank calls these; horizontal planes (fixed k) are gathered
 * to rank 0 one at a time, so rank 0 never holds the whole field.  Plane buffers are
 * indexed pl[j * Gg->nx + i] on the global theta grid (periodic ghosts filled). */
typedef struct { const Grid *G, *Gg; double *buf; size_t n; } PlaneIO;

static double *plane(PlaneIO *io, const double *a, int k, int slot)
{
    double *p = io->buf + (size_t)slot * io->n;
    par_gather_rows(io->G, a, k * io->G->ny, io->G->ny, io->Gg, p);
    return p;
}
#define PL(p, i, j) (p)[(size_t)(j) * Gg->nx + (i)]

/* vertical plane through the axis: theta_c(i=1) and the opposite half-plane */
void output_xz(const Grid *G, const Params *P, const Fields *F, double t, const char *tag)
{
    const Grid *Gg = global_grid(P);
    int root = par_rank() == 0;
    PlaneIO io = { G, Gg, NULL, (size_t)Gg->nx * Gg->ny };
    io.buf = root ? malloc(sizeof(double) * io.n * 4) : NULL;
    FILE *f = NULL;
    if (root) {
        char dir[1024], fn[1200];
        snprintf(dir, sizeof dir, "%s/slices", P->run_dir); ensure_dir(dir);
        snprintf(fn, sizeof fn, "%s/xz_%s.dat", dir, tag);
        f = fopen(fn, "w");
        if (f) {
            fprintf(f, "# xz plane through the cylinder axis at t = %.8g (theta = %.6g and theta + pi)\n", t, 0.5 * Gg->dth);
            fprintf(f, "# nx = %d nz = %d R = %.10g n_cells = %d\n", 2 * Gg->Nr, Gg->Nz, Gg->R, Gg->n_cells);
            fprintf(f, "# sidewall = %s T_bottom = %.10g T_top = %.10g Ra = %.6g Pr = %.6g Gamma = %.6g\n",
                    P->sidewall_conducting ? "conducting" : "insulating", 1.0, 0.0, P->Ra, P->Pr, P->aspect);
            fprintf(f, "# x z T uz ux   (T normalized 0..1; ux = in-plane horizontal velocity, uz vertical, free-fall units)\n");
            fprintf(f, "# z_top = %.10g plate_thickness = %.10g plate_conductivity = %.10g\n", Gg->Ztop,
                    Gg->has_solid ? P->interface_thickness[0] : 0.0, P->interface_conductivity_ratio[0]);
            fprintf(f, "# interfaces (z_bottom z_top of each, bottom to top):");
            for (int c = 0; c + 1 < Gg->n_cells; c++) fprintf(f, " %.10g %.10g", Gg->zf[Gg->ktop[c]], Gg->zf[Gg->kbot[c + 1]]);
            fprintf(f, "\n");
        }
    }
    int i0 = 1, i1 = 1 + Gg->Nt / 2;
    for (int k = 1; k <= Gg->Nz; k++) {
        double *T = plane(&io, F->T, k, 0), *Q = plane(&io, F->qr, k, 1);
        double *W0 = plane(&io, F->uz, k, 2), *W1 = plane(&io, F->uz, k + 1, 3);
        if (!root || !f) continue;
        for (int s = 0; s < 2; s++) {
            int ii = s == 0 ? i1 : i0, sg = s == 0 ? -1 : 1;
            for (int jj = 1; jj <= Gg->Nr; jj++) {
                int j = s == 0 ? Gg->Nr + 1 - jj : jj;
                double uz = 0.5 * (PL(W0, ii, j) + PL(W1, ii, j));
                double ur = 0.5 * ((Gg->rf[j] > 0 ? PL(Q, ii, j) / Gg->rf[j] : 0.0) + PL(Q, ii, j + 1) / Gg->rf[j + 1]);
                fprintf(f, "%.8e %.8e %.8e %.8e %.8e\n", sg * Gg->rc[j], Gg->zc[k], Tnorm(P, PL(T, ii, j)), uz, sg * ur);
            }
        }
    }
    if (f) fclose(f);
    free(io.buf);
}

/* 3D snapshot: legacy VTK structured grid (binary), read natively by VisIt */
static void output_snapshot_vtk(const Grid *G, const Params *P, const Fields *F, double t, int n)
{
    const Grid *Gg = global_grid(P);
    int root = par_rank() == 0;
    PlaneIO io = { G, Gg, NULL, (size_t)Gg->nx * Gg->ny };
    io.buf = root ? malloc(sizeof(double) * io.n * 4) : NULL;
    FILE *f = NULL;
    int nt = Gg->Nt + 1, nr = Gg->Nr, nz = Gg->Nz;    /* seam closed by repeating i=1 */
    long np = (long)nt * nr * nz;
    if (root) {
        char dir[1024], fn[1200];
        snprintf(dir, sizeof dir, "%s/snapshots", P->run_dir); ensure_dir(dir);
        snprintf(fn, sizeof fn, "%s/snap_%05d.vtk", dir, n);
        f = fopen(fn, "wb");
        if (f) {
            fprintf(f, "# vtk DataFile Version 3.0\nRBC t=%.8g Ra=%g Pr=%g Gamma=%g ncells=%d (T: 1 bottom, 0 top)\nBINARY\n",
                    t, P->Ra, P->Pr, P->aspect, P->n_cells);
            fprintf(f, "DATASET STRUCTURED_GRID\nDIMENSIONS %d %d %d\nPOINTS %ld float\n", nt, nr, nz, np);
            for (int k = 1; k <= nz; k++)
                for (int j = 1; j <= nr; j++)
                    for (int ii = 1; ii <= nt; ii++) {
                        int i = (ii == nt) ? 1 : ii;
                        double th = (i - 0.5) * Gg->dth;
                        put_be_float(f, (float)(Gg->rc[j] * cos(th)));
                        put_be_float(f, (float)(Gg->rc[j] * sin(th)));
                        put_be_float(f, (float)Gg->zc[k]);
                    }
            fprintf(f, "\nPOINT_DATA %ld\nSCALARS temperature float 1\nLOOKUP_TABLE default\n", np);
        }
    }
    for (int k = 1; k <= nz; k++) {
        double *T = plane(&io, F->T, k, 0);
        if (root && f) for (int j = 1; j <= nr; j++) for (int ii = 1; ii <= nt; ii++) {
            int i = (ii == nt) ? 1 : ii; put_be_float(f, (float)Tnorm(P, PL(T, i, j))); }
    }
    if (root && f) fprintf(f, "\nSCALARS pressure float 1\nLOOKUP_TABLE default\n");
    for (int k = 1; k <= nz; k++) {
        double *Pp = plane(&io, F->p, k, 0);
        if (root && f) for (int j = 1; j <= nr; j++) for (int ii = 1; ii <= nt; ii++) {
            int i = (ii == nt) ? 1 : ii; put_be_float(f, (float)PL(Pp, i, j)); }
    }
    if (root && f) fprintf(f, "\nVECTORS velocity float\n");
    for (int k = 1; k <= nz; k++) {
        double *U = plane(&io, F->ut, k, 0), *Q = plane(&io, F->qr, k, 1);
        double *W0 = plane(&io, F->uz, k, 2), *W1 = plane(&io, F->uz, k + 1, 3);
        if (!root || !f) continue;
        for (int j = 1; j <= nr; j++) for (int ii = 1; ii <= nt; ii++) {
            int i = (ii == nt) ? 1 : ii;
            double th = (i - 0.5) * Gg->dth;
            double ur = 0.5 * ((Gg->rf[j] > 0 ? PL(Q, i, j) / Gg->rf[j] : 0.0) + PL(Q, i, j + 1) / Gg->rf[j + 1]);
            double ut = 0.5 * (PL(U, i, j) + PL(U, i + 1, j));
            double uz = 0.5 * (PL(W0, i, j) + PL(W1, i, j));
            put_be_float(f, (float)(ur * cos(th) - ut * sin(th)));
            put_be_float(f, (float)(ur * sin(th) + ut * cos(th)));
            put_be_float(f, (float)uz);
        }
    }
    if (f) { fprintf(f, "\n"); fclose(f); }
    free(io.buf);
}

/* ------------------------------------------------------------------ HDF5 + XDMF
 * snapshots/grid.h5            X, Y, Z of the curvilinear mesh (written once)
 * snapshots/snap_NNNNN.h5      temperature (0..1), pressure, ux, uy, uz  [nz][nr][nt+1], float32
 * snapshots/snap_NNNNN.xmf     XDMF descriptor for one snapshot (open in VisIt / ParaView)
 * snapshots/snapshots.xmf      temporal collection of all snapshots (animation in VisIt)
 * Rank 0 writes plane by plane (hyperslabs), so serial HDF5 is enough even for MPI runs. */
#ifdef USE_HDF5
#include <hdf5.h>

static void xmf_grid(FILE *f, int n, double t, int nt1, int nr, int nz, const char *ind)
{
    char dims[96]; snprintf(dims, sizeof dims, "%d %d %d", nz, nr, nt1);
    fprintf(f, "%s<Grid Name=\"snap_%05d\" GridType=\"Uniform\">\n", ind, n);
    fprintf(f, "%s  <Time Value=\"%.8g\"/>\n", ind, t);
    fprintf(f, "%s  <Topology TopologyType=\"3DSMesh\" NumberOfElements=\"%s\"/>\n", ind, dims);
    fprintf(f, "%s  <Geometry GeometryType=\"X_Y_Z\">\n", ind);
    const char *xyz[3] = { "X", "Y", "Z" };
    for (int q = 0; q < 3; q++)
        fprintf(f, "%s    <DataItem Dimensions=\"%s\" NumberType=\"Float\" Precision=\"4\" Format=\"HDF\">grid.h5:/%s</DataItem>\n", ind, dims, xyz[q]);
    fprintf(f, "%s  </Geometry>\n", ind);
    const char *sc[2] = { "temperature", "pressure" }, *ds[2] = { "T", "p" };
    for (int q = 0; q < 2; q++) {
        fprintf(f, "%s  <Attribute Name=\"%s\" AttributeType=\"Scalar\" Center=\"Node\">\n", ind, sc[q]);
        fprintf(f, "%s    <DataItem Dimensions=\"%s\" NumberType=\"Float\" Precision=\"4\" Format=\"HDF\">snap_%05d.h5:/%s</DataItem>\n", ind, dims, n, ds[q]);
        fprintf(f, "%s  </Attribute>\n", ind);
    }
    fprintf(f, "%s  <Attribute Name=\"velocity\" AttributeType=\"Vector\" Center=\"Node\">\n", ind);
    fprintf(f, "%s    <DataItem ItemType=\"Function\" Function=\"JOIN($0, $1, $2)\" Dimensions=\"%s 3\">\n", ind, dims);
    const char *u[3] = { "ux", "uy", "uz" };
    for (int q = 0; q < 3; q++)
        fprintf(f, "%s      <DataItem Dimensions=\"%s\" NumberType=\"Float\" Precision=\"4\" Format=\"HDF\">snap_%05d.h5:/%s</DataItem>\n", ind, dims, n, u[q]);
    fprintf(f, "%s    </DataItem>\n%s  </Attribute>\n%s</Grid>\n", ind, ind, ind);
}

static void output_snapshot_h5(const Grid *G, const Params *P, const Fields *F, double t, int n)
{
    const Grid *Gg = global_grid(P);
    int root = par_rank() == 0;
    int nt1 = Gg->Nt + 1, nr = Gg->Nr, nz = Gg->Nz;
    PlaneIO io = { G, Gg, NULL, (size_t)Gg->nx * Gg->ny };
    io.buf = root ? malloc(sizeof(double) * io.n * 6) : NULL;
    char dir[1024], fn[1300];
    snprintf(dir, sizeof dir, "%s/snapshots", P->run_dir);
    hsize_t dims[3] = { (hsize_t)nz, (hsize_t)nr, (hsize_t)nt1 }, pdim[3] = { 1, (hsize_t)nr, (hsize_t)nt1 };
    hid_t file = -1, fs = -1, ms = -1, ds[5] = { -1, -1, -1, -1, -1 };
    const char *names[5] = { "T", "p", "ux", "uy", "uz" };
    float *pl = NULL;
    if (root) {
        ensure_dir(dir);
        fs = H5Screate_simple(3, dims, NULL); ms = H5Screate_simple(3, pdim, NULL);
        pl = malloc(sizeof(float) * (size_t)5 * nr * nt1);
        snprintf(fn, sizeof fn, "%s/grid.h5", dir);
        FILE *chk = fopen(fn, "rb");
        if (!chk) {                                   /* mesh coordinates, once per run */
            hid_t gf = H5Fcreate(fn, H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
            const char *xyz[3] = { "X", "Y", "Z" };
            for (int q = 0; q < 3; q++) {
                hid_t d = H5Dcreate2(gf, xyz[q], H5T_NATIVE_FLOAT, fs, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
                for (int k = 1; k <= nz; k++) {
                    for (int j = 1; j <= nr; j++) for (int ii = 1; ii <= nt1; ii++) {
                        int i = (ii == nt1) ? 1 : ii; double th = (i - 0.5) * Gg->dth;
                        pl[(size_t)(j - 1) * nt1 + ii - 1] = (float)(q == 0 ? Gg->rc[j] * cos(th) : q == 1 ? Gg->rc[j] * sin(th) : Gg->zc[k]);
                    }
                    hsize_t st[3] = { (hsize_t)(k - 1), 0, 0 };
                    H5Sselect_hyperslab(fs, H5S_SELECT_SET, st, NULL, pdim, NULL);
                    H5Dwrite(d, H5T_NATIVE_FLOAT, ms, fs, H5P_DEFAULT, pl);
                }
                H5Dclose(d);
            }
            H5Fclose(gf);
        } else fclose(chk);
        snprintf(fn, sizeof fn, "%s/snap_%05d.h5", dir, n);
        file = H5Fcreate(fn, H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
        for (int q = 0; q < 5; q++) ds[q] = H5Dcreate2(file, names[q], H5T_NATIVE_FLOAT, fs, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    }
    for (int k = 1; k <= nz; k++) {
        double *T = plane(&io, F->T, k, 0), *Pp = plane(&io, F->p, k, 1), *U = plane(&io, F->ut, k, 2);
        double *Q = plane(&io, F->qr, k, 3), *W0 = plane(&io, F->uz, k, 4), *W1 = plane(&io, F->uz, k + 1, 5);
        if (!root) continue;
        size_t m = (size_t)nr * nt1;
        for (int j = 1; j <= nr; j++) for (int ii = 1; ii <= nt1; ii++) {
            int i = (ii == nt1) ? 1 : ii; size_t o = (size_t)(j - 1) * nt1 + ii - 1;
            double th = (i - 0.5) * Gg->dth;
            double ur = 0.5 * ((Gg->rf[j] > 0 ? PL(Q, i, j) / Gg->rf[j] : 0.0) + PL(Q, i, j + 1) / Gg->rf[j + 1]);
            double ut = 0.5 * (PL(U, i, j) + PL(U, i + 1, j));
            pl[o] = (float)Tnorm(P, PL(T, i, j));
            pl[m + o] = (float)PL(Pp, i, j);
            pl[2 * m + o] = (float)(ur * cos(th) - ut * sin(th));
            pl[3 * m + o] = (float)(ur * sin(th) + ut * cos(th));
            pl[4 * m + o] = (float)(0.5 * (PL(W0, i, j) + PL(W1, i, j)));
        }
        hsize_t st[3] = { (hsize_t)(k - 1), 0, 0 };
        H5Sselect_hyperslab(fs, H5S_SELECT_SET, st, NULL, pdim, NULL);
        for (int q = 0; q < 5; q++) H5Dwrite(ds[q], H5T_NATIVE_FLOAT, ms, fs, H5P_DEFAULT, pl + q * m);
    }
    if (root) {
        for (int q = 0; q < 5; q++) H5Dclose(ds[q]);
        H5Fclose(file); H5Sclose(fs); H5Sclose(ms); free(pl);
        /* per-snapshot XDMF */
        snprintf(fn, sizeof fn, "%s/snap_%05d.xmf", dir, n);
        FILE *f = fopen(fn, "w");
        if (f) {
            fprintf(f, "<?xml version=\"1.0\" ?>\n<!DOCTYPE Xdmf SYSTEM \"Xdmf.dtd\" []>\n<Xdmf Version=\"2.0\">\n <Domain>\n");
            xmf_grid(f, n, t, nt1, nr, nz, "  ");
            fprintf(f, " </Domain>\n</Xdmf>\n");
            fclose(f);
        }
        /* temporal collection of all snapshots written so far */
        snprintf(fn, sizeof fn, "%s/index.txt", dir);
        f = fopen(fn, "a"); if (f) { fprintf(f, "%d %.10g\n", n, t); fclose(f); }
        f = fopen(fn, "r");
        snprintf(fn, sizeof fn, "%s/snapshots.xmf", dir);
        FILE *g = fopen(fn, "w");
        if (f && g) {
            fprintf(g, "<?xml version=\"1.0\" ?>\n<!DOCTYPE Xdmf SYSTEM \"Xdmf.dtd\" []>\n<Xdmf Version=\"2.0\">\n <Domain>\n");
            fprintf(g, "  <Grid Name=\"time_series\" GridType=\"Collection\" CollectionType=\"Temporal\">\n");
            int nn, cnt = 0, cap = 1024; double tt;
            int *ns = malloc(cap * sizeof(int)); double *ts = malloc(cap * sizeof(double));
            while (fscanf(f, "%d %lf", &nn, &tt) == 2) {           /* restarts may repeat a number: keep the last */
                int q; for (q = 0; q < cnt && ns[q] != nn; q++) ;
                if (q == cnt) { if (cnt == cap) { cap *= 2; ns = realloc(ns, cap * sizeof(int)); ts = realloc(ts, cap * sizeof(double)); } cnt++; }
                ns[q] = nn; ts[q] = tt;
            }
            for (int q = 0; q < cnt; q++) xmf_grid(g, ns[q], ts[q], nt1, nr, nz, "   ");
            free(ns); free(ts);
            fprintf(g, "  </Grid>\n </Domain>\n</Xdmf>\n");
        }
        if (f) fclose(f);
        if (g) fclose(g);
    }
    free(io.buf);
}
#endif

void output_snapshot(const Grid *G, const Params *P, const Fields *F, double t, int n)
{
    if (P->snapshot_vtk) output_snapshot_vtk(G, P, F, t, n);
    if (P->snapshot_hdf5) {
#ifdef USE_HDF5
        output_snapshot_h5(G, P, F, t, n);
#else
        static int warned = 0;
        if (!warned && par_rank() == 0)
            fprintf(stderr, "snapshot_hdf5 = 1 but the code was built without HDF5 (make HDF5=1); skipping\n");
        warned = 1;
#endif
    }
}
