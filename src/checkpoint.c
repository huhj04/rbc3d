/* checkpoint.c -- restart files, one directory per checkpoint:
 *   <run_dir>/checkpoints/ckpt_<step>/fields.bin  (ut, qr, uz, T, p; float64, ghosts incl.)
 *   <run_dir>/checkpoints/ckpt_<step>/stab.bin    (Nusselt history for the stabilization test)
 *   <run_dir>/checkpoints/ckpt_<step>/meta.txt    (time, step, dt, grid, parameters)
 *   <run_dir>/checkpoints/latest -> ckpt_<step>
 * Written every ckpt_every_steps steps, on SIGUSR1/SIGTERM (wall time), and at the end.
 * Each checkpoint is written to a temporary directory and renamed, so a job killed
 * mid-write never damages the previous checkpoint. */
#include "rbc.h"
#include <stdlib.h>
#include <string.h>
#include <signal.h>
#include <dirent.h>
#include <unistd.h>
#include <sys/stat.h>

volatile int g_walltime_signal = 0;
static void on_signal(int s) { (void)s; g_walltime_signal = 1; }

void checkpoint_install_signal(void)
{
    signal(SIGUSR1, on_signal);
    signal(SIGTERM, on_signal);
}

static void rm_dir(const char *d)
{
    DIR *D = opendir(d); if (!D) return;
    struct dirent *e; char fn[1400];
    while ((e = readdir(D))) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        snprintf(fn, sizeof fn, "%s/%s", d, e->d_name); unlink(fn);
    }
    closedir(D); rmdir(d);
}

static int cmpstr(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }

static void prune(const char *root, int keep)
{
    DIR *D = opendir(root); if (!D) return;
    char *names[4096]; int n = 0; struct dirent *e;
    while ((e = readdir(D)) && n < 4096)
        if (!strncmp(e->d_name, "ckpt_", 5)) names[n++] = strdup(e->d_name);
    closedir(D);
    qsort(names, n, sizeof(char *), cmpstr);
    char fn[1400];
    for (int q = 0; q < n; q++) {
        if (q < n - keep) { snprintf(fn, sizeof fn, "%s/%s", root, names[q]); rm_dir(fn); }
        free(names[q]);
    }
}

static RBC_TLS Grid Gck; static RBC_TLS int gck_init = 0;
const Grid *global_grid(const Params *P)
{
    if (!gck_init) { grid_build(&Gck, P, 1); gck_init = 1; }
    return &Gck;
}

/* all ranks call: fields are gathered to rank 0, which writes the directory */
int checkpoint_write(const Grid *G, const Params *P, const Fields *F, double t, long step,
                     double dt, const StabHist *S)
{
    char root[1024], tmp[1100], fin[1100], fn[1300], name[64];
    int me = par_rank(), err = 0;
    const Grid *Gg = global_grid(P);
    snprintf(root, sizeof root, "%s/checkpoints", P->run_dir);
    snprintf(name, sizeof name, "ckpt_%010ld", step);
    snprintf(tmp, sizeof tmp, "%s/.tmp_%s", root, name);
    snprintf(fin, sizeof fin, "%s/%s", root, name);
    FILE *f = NULL;
    double *g = NULL;
    size_t ng = (size_t)Gg->nx * Gg->ny;           /* one horizontal plane (k) at a time */
    if (me == 0) {
        ensure_dir(root); rm_dir(tmp); mkdir(tmp, 0755);
        snprintf(fn, sizeof fn, "%s/fields.bin", tmp);
        f = fopen(fn, "wb"); if (!f) err = 1;
        g = malloc(sizeof(double) * ng);
    }
    const double *arr[5] = { F->ut, F->qr, F->uz, F->T, F->p };
    for (int q = 0; q < 5; q++)
        for (int k = 0; k < G->nz; k++) {
            par_gather_rows(G, arr[q], k * G->ny, G->ny, Gg, g);
            if (me == 0 && f && fwrite(g, sizeof(double), ng, f) != ng) err = 1;
        }
    if (me == 0) {
        free(g);
        if (f && fclose(f)) err = 1;          /* a full disk / quota often shows up only at close */
        snprintf(fn, sizeof fn, "%s/stab.bin", tmp);
        f = fopen(fn, "wb");
        if (!f) err = 1;
        else {
            size_t n = (size_t)S->n, ok = fwrite(&S->n, sizeof(int), 1, f);
            ok += fwrite(S->t, sizeof(double), n, f) + fwrite(S->nh, sizeof(double), n, f) + fwrite(S->nc, sizeof(double), n, f);
            if (ok != 1 + 3 * n) err = 1;
            if (fclose(f)) err = 1;
        }
        snprintf(fn, sizeof fn, "%s/meta.txt", tmp);
        f = fopen(fn, "w");
        if (!f) err = 1;
        else {
            fprintf(f, "time = %.17g\nstep = %ld\ndt = %.17g\nNt_total = %d\nNr_total = %d\nNz_total = %d\nversion = %s\nranks = %d\n",
                    t, step, dt, G->Nt, G->Nr, G->Nz, RBC_VERSION, par_size());
            fprintf(f, "# parameters used\n");
            params_write(P, f);
            if (ferror(f)) err = 1;
            if (fclose(f)) err = 1;
        }
        if (err) rm_dir(tmp);                 /* incomplete: discard it, keep the previous checkpoint */
        if (!err) {
            rm_dir(fin);
            if (rename(tmp, fin)) err = 1;
            char lnk[1100], lnktmp[1100];
            snprintf(lnk, sizeof lnk, "%s/latest", root);
            snprintf(lnktmp, sizeof lnktmp, "%s/.latest_tmp", root);
            unlink(lnktmp);
            if (!err && symlink(name, lnktmp) == 0) rename(lnktmp, lnk);
            prune(root, P->ckpt_keep > 0 ? P->ckpt_keep : 1);
        }
    }
    par_barrier();
    return err ? -1 : 0;
}

int checkpoint_find_latest(const Params *P, char *out, size_t n)
{
    char lnk[1100];
    snprintf(lnk, sizeof lnk, "%s/checkpoints/latest", P->run_dir);
    struct stat st;
    if (stat(lnk, &st) != 0) return -1;
    snprintf(out, n, "%s", lnk);
    return 0;
}

/* rank-0 (or serial) read of a checkpoint into a GLOBAL grid/fields */
int checkpoint_read_global(const Grid *G, Fields *F, double *t, long *step,
                           double *dt, StabHist *S, const char *dir)
{
    char fn[1300], line[512];
    snprintf(fn, sizeof fn, "%s/meta.txt", dir);
    FILE *f = fopen(fn, "r"); if (!f) return -1;
    int nt = -1, nr = -1, nz = -1;
    while (fgets(line, sizeof line, f)) {
        sscanf(line, "time = %lf", t); sscanf(line, "step = %ld", step); sscanf(line, "dt = %lf", dt);
        sscanf(line, "Nt_total = %d", &nt); sscanf(line, "Nr_total = %d", &nr); sscanf(line, "Nz_total = %d", &nz);
    }
    fclose(f);
    if (nt != G->Nt || nr != G->Nr || nz != G->Nz) return -2;   /* caller interpolates (regrid.c) */
    snprintf(fn, sizeof fn, "%s/fields.bin", dir);
    f = fopen(fn, "rb"); if (!f) return -1;
    double *arr[5] = { F->ut, F->qr, F->uz, F->T, F->p };
    for (int q = 0; q < 5; q++) if (fread(arr[q], sizeof(double), F->n, f) != F->n) { fclose(f); return -3; }
    fclose(f);
    snprintf(fn, sizeof fn, "%s/stab.bin", dir);
    f = fopen(fn, "rb");
    if (f) {
        int n = 0;
        if (fread(&n, sizeof(int), 1, f) == 1 && n > 0) {
            double *tt = malloc(n * sizeof(double)), *a = malloc(n * sizeof(double)), *b = malloc(n * sizeof(double));
            size_t ok = fread(tt, sizeof(double), n, f) + fread(a, sizeof(double), n, f) + fread(b, sizeof(double), n, f);
            if (ok == (size_t)3 * n) { S->n = 0; for (int q = 0; q < n; q++) stab_push(S, tt[q], a[q], b[q]); }
            free(tt); free(a); free(b);
        }
        fclose(f);
    }
    return 0;
}

/* distributed read (all ranks call): rank 0 reads, fields are scattered */
int checkpoint_read(const Grid *G, const Params *P, Fields *F, double *t, long *step,
                    double *dt, StabHist *S, const char *dir)
{
    if (par_size() == 1) return checkpoint_read_global(G, F, t, step, dt, S, dir);
    /* parallel: rank 0 reads meta + history, then streams the fields plane by plane */
    const Grid *Gg = global_grid(P);
    int e = 0; char fn[1300], line[512];
    double hdr[6] = { 0 };
    if (par_rank() == 0) {
        snprintf(fn, sizeof fn, "%s/meta.txt", dir);
        FILE *f = fopen(fn, "r");
        int nt = -1, nr = -1, nz = -1; double tt = 0, dd = 0; long ss = 0;
        if (!f) e = -1;
        else {
            while (fgets(line, sizeof line, f)) {
                sscanf(line, "time = %lf", &tt); sscanf(line, "step = %ld", &ss); sscanf(line, "dt = %lf", &dd);
                sscanf(line, "Nt_total = %d", &nt); sscanf(line, "Nr_total = %d", &nr); sscanf(line, "Nz_total = %d", &nz);
            }
            fclose(f);
            if (nt != G->Nt || nr != G->Nr || nz != G->Nz) e = -2;
        }
        hdr[0] = tt; hdr[1] = (double)ss; hdr[2] = dd;
    }
    par_bcast(&e, sizeof e);
    if (e) return e;
    par_bcast(hdr, sizeof hdr);
    *t = hdr[0]; *step = (long)hdr[1]; *dt = hdr[2];
    FILE *f = NULL; double *g = NULL; size_t ng = (size_t)Gg->nx * Gg->ny;
    if (par_rank() == 0) {
        snprintf(fn, sizeof fn, "%s/fields.bin", dir);
        f = fopen(fn, "rb"); if (!f) e = -1;
        g = malloc(sizeof(double) * ng);
    }
    par_bcast(&e, sizeof e);
    if (e) { free(g); return e; }
    double *loc[5] = { F->ut, F->qr, F->uz, F->T, F->p };
    for (int q = 0; q < 5; q++) {
        for (int k = 0; k < G->nz; k++) {
            if (par_rank() == 0 && fread(g, sizeof(double), ng, f) != ng) e = -3;
            par_scatter_rows(G, loc[q], k * G->ny, G->ny, Gg, g);
        }
        halo_theta(G, loc[q]);
    }
    if (par_rank() == 0) { fclose(f); free(g); }
    par_bcast(&e, sizeof e);
    if (e) return e;
    /* stabilization history */
    int n = 0;
    if (par_rank() == 0) {
        snprintf(fn, sizeof fn, "%s/stab.bin", dir);
        FILE *fs = fopen(fn, "rb");
        S->n = 0;
        if (fs) {
            if (fread(&n, sizeof(int), 1, fs) == 1 && n > 0) {
                double *tt = malloc(n * sizeof(double)), *a = malloc(n * sizeof(double)), *b = malloc(n * sizeof(double));
                size_t ok = fread(tt, sizeof(double), n, fs) + fread(a, sizeof(double), n, fs) + fread(b, sizeof(double), n, fs);
                if (ok == (size_t)3 * n) for (int q = 0; q < n; q++) stab_push(S, tt[q], a[q], b[q]); else n = 0;
                free(tt); free(a); free(b);
            } else n = 0;
            fclose(fs);
        }
    }
    par_bcast(&n, sizeof n);
    if (par_rank() != 0) { S->n = 0; for (int q = 0; q < n; q++) stab_push(S, 0, 0, 0); }
    if (n > 0) { par_bcast(S->t, n * sizeof(double)); par_bcast(S->nh, n * sizeof(double)); par_bcast(S->nc, n * sizeof(double)); }
    return 0;
}
