/* params.c -- input file (key = value), defaults, range checks, feasibility. */
#include "rbc.h"
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>

void params_defaults(Params *P)
{
    memset(P, 0, sizeof(*P));
    P->Ra = 1e5; P->Pr = 1.0;
    P->aspect = 1.0; P->n_cells = 1;
    for (int q = 0; q < RBC_MAXC; q++) {
        P->interface_model[q] = 0; P->interface_thickness[q] = 0.0; P->interface_conductivity_ratio[q] = 1.0;
        P->interface_capacity_ratio[q] = 1.0; P->interface_points[q] = 8; P->interface_wall_contact[q] = 1;
        P->fluid_viscosity_ratio[q] = P->fluid_diffusivity_ratio[q] = 1.0;
        P->fluid_expansion_ratio[q] = P->fluid_conductivity_ratio[q] = 1.0;
        P->Nz_cell[q] = 32;
    }
    P->nv_model = P->nv_thick = P->nv_lam = P->nv_cap = P->nv_pts = P->nv_contact = 1;
    P->nv_fnu = P->nv_fkap = P->nv_fbeta = P->nv_fk = P->nv_nz = 1;
    P->sidewall_conducting = 0;
    P->Nt = 32; P->Nr = 16; P->refine = 1;
    P->z_cluster = 1.5; P->r_cluster = 1.2;
    P->axis_filter = 1; P->implicit_diffusion = 0; P->implicit_dt_factor = 20.0;   /* CN/ADI with Rai-Moin splitting (session 4): stable to factor >= 50 */
    P->t_end = 200.0; P->cfl = 0.5; P->dt_max = 0.05; P->dt_init = 1e-3;
    P->max_steps = 0;
    P->stab_tol = 1e-4; P->stab_window = 20.0; P->t_min_stab = 20.0;
    P->xz_interval = 0.0; P->snapshot_interval = 0.0; P->profile_interval = 0.0;
    P->timeseries_every = 10;
    P->snapshot_vtk = 1; P->snapshot_hdf5 = 0;
    P->ckpt_every_steps = 5000; P->ckpt_keep = 3;
    strcpy(P->restart, "auto");
    P->init_noise = 1e-2; P->seed = 12345;
    P->skip_subcritical = 0;
    strcpy(P->run_dir, "run");
}

static char *trim(char *s)
{
    while (isspace((unsigned char)*s)) s++;
    char *e = s + strlen(s);
    while (e > s && isspace((unsigned char)e[-1])) *--e = 0;
    return s;
}

/* list values: "a, b, c" or "a b c"; returns the number of values (at most RBC_MAXC) */
static int split_list(char *val, char **tok)
{
    int n = 0;
    for (char *t = strtok(val, ", \t"); t && n < RBC_MAXC; t = strtok(NULL, ", \t")) tok[n++] = t;
    return n;
}
#define LISTD(name, nv) if (!strcmp(key, #name)) { char *tk[RBC_MAXC]; int n = split_list(val, tk); \
        for (int q = 0; q < n; q++) { P->name[q] = atof(tk[q]); } P->nv = n; if (!n) bad++; continue; }
#define LISTI(name, nv) if (!strcmp(key, #name)) { char *tk[RBC_MAXC]; int n = split_list(val, tk); \
        for (int q = 0; q < n; q++) { P->name[q] = atoi(tk[q]); } P->nv = n; if (!n) bad++; continue; }
#define SETD(name) if (!strcmp(key, #name)) { P->name = atof(val); continue; }
#define SETI(name) if (!strcmp(key, #name)) { P->name = atoi(val); continue; }
#define SETL(name) if (!strcmp(key, #name)) { P->name = atol(val); continue; }
#define SETS(name) if (!strcmp(key, #name)) { snprintf(P->name, sizeof(P->name), "%s", val); continue; }

static int params_read_any(Params *P, const char *file, int strict);
int params_read(Params *P, const char *file) { return params_read_any(P, file, 1); }
int params_read_meta(Params *P, const char *file) { return params_read_any(P, file, 0); }

static int params_read_any(Params *P, const char *file, int strict)
{
    FILE *f = fopen(file, "r");
    if (!f) { if (strict) fprintf(stderr, "cannot open input file %s\n", file); return -1; }
    if (strict) snprintf(P->input_file, sizeof(P->input_file), "%s", file);
    char line[1024];
    int nline = 0, bad = 0;
    while (fgets(line, sizeof line, f)) {
        nline++;
        char *h = strchr(line, '#'); if (h) *h = 0;
        char *eq = strchr(line, '=');
        if (!eq) { if (strict && strlen(trim(line))) { fprintf(stderr, "line %d: no '='\n", nline); bad++; } continue; }
        *eq = 0;
        char *key = trim(line), *val = trim(eq + 1);
        if (!strcmp(key, "sidewall_thermal")) {
            if (!strcmp(val, "conducting")) P->sidewall_conducting = 1;
            else if (!strcmp(val, "insulating")) P->sidewall_conducting = 0;
            else { fprintf(stderr, "sidewall_thermal must be conducting|insulating\n"); bad++; }
            continue;
        }
        if (!strcmp(key, "interface_model")) {
            char *tk[RBC_MAXC]; int n = split_list(val, tk);
            for (int q = 0; q < n; q++) {
                if (!strcmp(tk[q], "resolved")) P->interface_model[q] = 0;
                else if (!strcmp(tk[q], "lumped")) P->interface_model[q] = 1;
                else { fprintf(stderr, "interface_model must be resolved|lumped (got '%s')\n", tk[q]); bad++; }
            }
            P->nv_model = n; if (!n) bad++;
            continue;
        }
        SETD(Ra) SETD(Pr)
        SETI(n_cells)
        LISTD(interface_thickness, nv_thick) LISTD(interface_conductivity_ratio, nv_lam)
        LISTD(interface_capacity_ratio, nv_cap) LISTI(interface_points, nv_pts) LISTI(interface_wall_contact, nv_contact)
        LISTD(fluid_viscosity_ratio, nv_fnu) LISTD(fluid_diffusivity_ratio, nv_fkap)
        LISTD(fluid_expansion_ratio, nv_fbeta) LISTD(fluid_conductivity_ratio, nv_fk)
        LISTI(Nz_cell, nv_nz)
        SETI(Nt) SETI(Nr) SETI(refine) SETD(z_cluster) SETD(r_cluster)
        SETI(axis_filter) SETI(implicit_diffusion) SETD(implicit_dt_factor)
        SETD(t_end) SETD(cfl) SETD(dt_max) SETD(dt_init) SETL(max_steps)
        SETD(stab_tol) SETD(stab_window) SETD(t_min_stab)
        SETD(xz_interval) SETD(snapshot_interval) SETD(profile_interval)
        SETI(timeseries_every) SETI(snapshot_vtk) SETI(snapshot_hdf5)
        SETL(ckpt_every_steps) SETI(ckpt_keep) SETS(restart)
        SETD(init_noise) SETI(skip_subcritical) SETS(run_dir)
        if (!strcmp(key, "aspect_ratio")) { P->aspect = atof(val); continue; }
        if (!strcmp(key, "seed")) { P->seed = (unsigned)atol(val); continue; }
        if (strict) { fprintf(stderr, "line %d: unknown key '%s'\n", nline, key); bad++; }
    }
    fclose(f);
    return bad ? -1 : 0;
}

/* Lists: one value = the same for every entry; otherwise exactly one per interface / cell. */
static int expand_i(int *a, int *nv, int need, const char *name, FILE *log)
{
    if (need <= 0) { *nv = 1; return 0; }
    if (*nv == 1) { for (int q = 1; q < need; q++) a[q] = a[0]; *nv = need > 1 ? need : 1; return 0; }
    if (*nv != need) { fprintf(log, "ERROR: %s has %d values; give 1 value or %d (one per %s)\n", name, *nv, need,
                               strncmp(name, "interface", 9) ? "cell" : "interface"); return 1; }
    return 0;
}
static int expand_d(double *a, int *nv, int need, const char *name, FILE *log)
{
    if (need <= 0) { *nv = 1; return 0; }
    if (*nv == 1) { for (int q = 1; q < need; q++) a[q] = a[0]; *nv = need > 1 ? need : 1; return 0; }
    if (*nv != need) { fprintf(log, "ERROR: %s has %d values; give 1 value or %d (one per %s)\n", name, *nv, need,
                               strncmp(name, "interface", 9) ? "cell" : "interface"); return 1; }
    return 0;
}

int params_finalize(Params *P, FILE *log)
{
    int N = P->n_cells, e = 0;
    if (N < 1 || N > RBC_MAXC) { fprintf(log, "ERROR: n_cells must be in [1, %d]\n", RBC_MAXC); return 1; }
    e += expand_i(P->interface_model, &P->nv_model, N - 1, "interface_model", log);
    e += expand_d(P->interface_thickness, &P->nv_thick, N - 1, "interface_thickness", log);
    e += expand_d(P->interface_conductivity_ratio, &P->nv_lam, N - 1, "interface_conductivity_ratio", log);
    e += expand_d(P->interface_capacity_ratio, &P->nv_cap, N - 1, "interface_capacity_ratio", log);
    e += expand_i(P->interface_points, &P->nv_pts, N - 1, "interface_points", log);
    e += expand_i(P->interface_wall_contact, &P->nv_contact, N - 1, "interface_wall_contact", log);
    e += expand_d(P->fluid_viscosity_ratio, &P->nv_fnu, N, "fluid_viscosity_ratio", log);
    e += expand_d(P->fluid_diffusivity_ratio, &P->nv_fkap, N, "fluid_diffusivity_ratio", log);
    e += expand_d(P->fluid_expansion_ratio, &P->nv_fbeta, N, "fluid_expansion_ratio", log);
    e += expand_d(P->fluid_conductivity_ratio, &P->nv_fk, N, "fluid_conductivity_ratio", log);
    e += expand_i(P->Nz_cell, &P->nv_nz, N, "Nz_cell", log);
    return e;
}

/* number of grid rows of a plate (0 = ideal thin interface) */
static int plate_rows(const Params *P, int p)
{
    if (P->interface_model[p] == 1) return 1;
    return P->interface_thickness[p] > 0 ? P->interface_points[p] * P->refine : 0;
}
int params_total_nz(const Params *P)
{
    int nz = 0;
    for (int c = 0; c < P->n_cells; c++) nz += P->Nz_cell[c] * P->refine;
    for (int p = 0; p < P->n_cells - 1; p++) nz += plate_rows(P, p);
    return nz;
}

/* Rough onset estimate, used only for warnings and the optional subcritical short-cut.
 *   Gamma >= 0.2: 1708 (1 + C/Gamma^2)^2 with C = 0.486, which reproduces the
 *                 linear-stability value Ra_c = 3773 (m = 1) at Gamma = D/H = 1, insulating;
 *   Gamma <  0.2: 810 Gamma^-3.95 (quasi-1D DNS fit, Zwirner, Tilgner & Shishkina 2020).
 * Conducting sidewalls raise the onset; a factor 1.3 is applied as a rough guide. */
double rac_estimate(double aspect, int conducting)
{
    double r;
    if (aspect >= 0.2) { double x = 1.0 + 0.486 / (aspect * aspect); r = 1708.0 * x * x; }
    else r = 810.0 * pow(aspect, -3.95);
    return conducting ? 1.3 * r : r;
}

int params_check(const Params *P, FILE *log)
{
    int err = 0;
#define REQ(cond, msg) if (!(cond)) { fprintf(log, "ERROR: %s\n", msg); err++; }
#define WARN(cond, msg) if (!(cond)) { fprintf(log, "WARNING: %s\n", msg); }
    REQ(P->Ra >= 1e3 && P->Ra <= 1e12, "Ra must be in [1e3, 1e12]");
    REQ(P->Pr >= 1e-3 && P->Pr <= 1e2, "Pr must be in [1e-3, 1e2]");
    REQ(P->aspect >= 1e-6 && P->aspect <= 1e3, "aspect_ratio must be in [1e-6, 1e3]");
    REQ(P->n_cells >= 1 && P->n_cells <= RBC_MAXC, "n_cells must be in [1, 256]");
    char msg[256];
    for (int p = 0; p < P->n_cells - 1; p++) {
        double e = P->interface_thickness[p], lam = P->interface_conductivity_ratio[p], cap = P->interface_capacity_ratio[p];
        snprintf(msg, sizeof msg, "interface %d: thickness must be >= 0", p + 1); REQ(e >= 0.0, msg);
        snprintf(msg, sizeof msg, "interface %d: conductivity and capacity ratios must be > 0", p + 1); REQ(lam > 0.0 && cap > 0.0, msg);
        if (P->interface_model[p] == 1) {
            snprintf(msg, sizeof msg, "interface %d: a lumped plate needs interface_thickness > 0 (its real thickness)", p + 1);
            REQ(e > 0.0, msg);
            /* lumped is valid when the plate conducts much better than the fluid layers next to it:
             * through its thickness  lam >> 2 Nu e  and sideways  lam e / R >> 1 */
            double Nu = fmax(1.0, 0.124 * pow(P->Ra, 0.309)), R = 0.5 * P->aspect;
            if (e > 0 && (lam < 10.0 * 2.0 * Nu * e || lam * e / R < 10.0)) {
                snprintf(msg, sizeof msg, "interface %d: conductivity ratio %g may be too low for a lumped (uniform-temperature) "
                         "plate (need lam >> 2 Nu e = %.3g and lam e / R >> 1: %.3g); consider interface_model = resolved",
                         p + 1, lam, 2.0 * Nu * e, lam * e / R);
                WARN(0, msg);
            }
        } else {
            snprintf(msg, sizeof msg, "interface %d: interface_points must be >= 2 for a resolved plate", p + 1);
            REQ(e == 0.0 || P->interface_points[p] >= 2, msg);
            snprintf(msg, sizeof msg, "interface %d: thickness 0 (ideal thin interface): the conductivity/capacity ratios have no effect", p + 1);
            WARN(!(e == 0.0 && (lam != 1.0 || cap != 1.0)), msg);
            snprintf(msg, sizeof msg, "interface %d: interface_wall_contact applies to lumped plates only (resolved plates always "
                     "touch the sidewall)", p + 1);
            WARN(P->interface_wall_contact[p] == 1, msg);
        }
    }
    for (int c = 0; c < P->n_cells; c++) {
        snprintf(msg, sizeof msg, "cell %d: fluid ratios must be > 0", c + 1);
        REQ(P->fluid_viscosity_ratio[c] > 0 && P->fluid_diffusivity_ratio[c] > 0 && P->fluid_expansion_ratio[c] > 0 &&
            P->fluid_conductivity_ratio[c] > 0, msg);
        snprintf(msg, sizeof msg, "cell %d: Nz_cell must be >= 4", c + 1); REQ(P->Nz_cell[c] >= 4, msg);
    }
    REQ(P->Nt >= 4 && P->Nt % 2 == 0, "Nt must be even and >= 4");
    REQ(P->Nr >= 2, "Nr >= 2 required");
    REQ(P->refine >= 1, "refine must be >= 1");
    REQ(P->t_end > 0, "t_end must be > 0");
    REQ(P->ckpt_every_steps >= 1, "ckpt_every_steps must be >= 1");
    REQ(P->cfl > 0 && P->cfl <= 1.5, "cfl must be in (0, 1.5]");
    WARN(P->aspect >= 0.05, "aspect ratio < 0.05: very thin column, needs Nz_cell >> Nr and long runs");
    WARN(P->aspect <= 32, "aspect ratio > 32: horizontal points scale with Gamma^2; a Cartesian periodic code is cheaper");
    return err;
}

/* a list is written as one value when all its entries are equal */
static void wlist_d(FILE *f, const char *name, const double *a, int n)
{
    int same = 1; for (int q = 1; q < n; q++) if (a[q] != a[0]) same = 0;
    fprintf(f, "%s = %.10g", name, a[0]);
    if (!same) for (int q = 1; q < n; q++) fprintf(f, ", %.10g", a[q]);
    fprintf(f, "\n");
}
static void wlist_i(FILE *f, const char *name, const int *a, int n)
{
    int same = 1; for (int q = 1; q < n; q++) if (a[q] != a[0]) same = 0;
    fprintf(f, "%s = %d", name, a[0]);
    if (!same) for (int q = 1; q < n; q++) fprintf(f, ", %d", a[q]);
    fprintf(f, "\n");
}
void params_write(const Params *P, FILE *f)
{
    int N = P->n_cells, Ni = N > 1 ? N - 1 : 1;
    fprintf(f, "Ra = %.10g\nPr = %.10g\naspect_ratio = %.10g\nn_cells = %d\n", P->Ra, P->Pr, P->aspect, P->n_cells);
    {
        int same = 1; for (int q = 1; q < Ni; q++) if (P->interface_model[q] != P->interface_model[0]) same = 0;
        fprintf(f, "interface_model = %s", P->interface_model[0] ? "lumped" : "resolved");
        if (!same) for (int q = 1; q < Ni; q++) fprintf(f, ", %s", P->interface_model[q] ? "lumped" : "resolved");
        fprintf(f, "\n");
    }
    wlist_d(f, "interface_thickness", P->interface_thickness, Ni);
    wlist_d(f, "interface_conductivity_ratio", P->interface_conductivity_ratio, Ni);
    wlist_d(f, "interface_capacity_ratio", P->interface_capacity_ratio, Ni);
    wlist_i(f, "interface_points", P->interface_points, Ni);
    wlist_i(f, "interface_wall_contact", P->interface_wall_contact, Ni);
    wlist_d(f, "fluid_viscosity_ratio", P->fluid_viscosity_ratio, N);
    wlist_d(f, "fluid_diffusivity_ratio", P->fluid_diffusivity_ratio, N);
    wlist_d(f, "fluid_expansion_ratio", P->fluid_expansion_ratio, N);
    wlist_d(f, "fluid_conductivity_ratio", P->fluid_conductivity_ratio, N);
    fprintf(f, "sidewall_thermal = %s\n", P->sidewall_conducting ? "conducting" : "insulating");
    fprintf(f, "Nt = %d\nNr = %d\n", P->Nt, P->Nr);
    wlist_i(f, "Nz_cell", P->Nz_cell, N);
    fprintf(f, "refine = %d\nz_cluster = %g\nr_cluster = %g\naxis_filter = %d\n",
            P->refine, P->z_cluster, P->r_cluster, P->axis_filter);
    fprintf(f, "implicit_diffusion = %d\nimplicit_dt_factor = %g\n", P->implicit_diffusion, P->implicit_dt_factor);
    fprintf(f, "t_end = %g\ncfl = %g\ndt_max = %g\ndt_init = %g\nmax_steps = %ld\n", P->t_end, P->cfl, P->dt_max, P->dt_init, P->max_steps);
    fprintf(f, "stab_tol = %g\nstab_window = %g\nt_min_stab = %g\n", P->stab_tol, P->stab_window, P->t_min_stab);
    fprintf(f, "xz_interval = %g\nsnapshot_interval = %g\nprofile_interval = %g\ntimeseries_every = %d\n",
            P->xz_interval, P->snapshot_interval, P->profile_interval, P->timeseries_every);
    fprintf(f, "snapshot_vtk = %d\nsnapshot_hdf5 = %d\n", P->snapshot_vtk, P->snapshot_hdf5);
    fprintf(f, "ckpt_every_steps = %ld\nckpt_keep = %d\nrestart = %s\n", P->ckpt_every_steps, P->ckpt_keep, P->restart);
    fprintf(f, "init_noise = %g\nseed = %u\nskip_subcritical = %d\nrun_dir = %s\n", P->init_noise, P->seed, P->skip_subcritical, P->run_dir);
}

/* Order-of-magnitude cost estimate (Groetzbach / Shishkina criteria). */
void feasibility_report(const Params *P, FILE *log)
{
    double Ra = P->Ra, Pr = P->Pr, G = P->aspect;
    double Nu = (Ra < 1e4) ? 1.0 + 0.1 * pow(Ra / 1e3, 0.3) : 0.124 * pow(Ra, 0.309);
    if (Nu < 1) Nu = 1;
    double eta = M_PI * pow(Pr * Pr / (Ra * Nu), 0.25);          /* Kolmogorov / H */
    if (Pr > 1) eta /= sqrt(Pr);                                  /* Batchelor scale */
    double nbl = fmax(6.0, 0.35 * pow(Ra, 0.15));
    /* factors calibrated on Stevens et al. (2010) grids (Gamma = 1/2, Ra = 2e9: 385x97x385) */
    double Nz = fmax(1.6 / eta, 4.0 * nbl) * P->n_cells;   /* reference fluid in every cell */
    double Nr = fmax(0.8 * G / eta, 3.0 * nbl);
    double Nt = fmax(M_PI * G / eta, 16.0);
    double pts = Nz * Nr * Nt;
    double steps = 300.0 / (0.5 * eta);                           /* ~300 t_f, dt ~ eta/U */
    double corehours = pts * steps * 2e-6 / 3600.0;               /* ~2 us per point-step */
    double mem_gb = pts * 20 * 8 / 1e9;
    fprintf(log, "--- feasibility estimate (order of magnitude) ---\n");
    fprintf(log, "  Nu ~ %.3g, eta/H ~ %.3g, boundary-layer points >= %.0f\n", Nu, eta, nbl);
    fprintf(log, "  suggested grid ~ Nt %.0f x Nr %.0f x Nz %.0f = %.3g points\n", Nt, Nr, Nz, pts);
    fprintf(log, "  memory ~ %.3g GB, cost ~ %.3g core-hours for ~300 free-fall times\n", mem_gb, corehours);
    double rac = rac_estimate(G, P->sidewall_conducting);
    fprintf(log, "  estimated onset Ra_c(Gamma=%g) ~ %.3g (rough formula)\n", G, rac);
    if (corehours > 2000.0 * 48.0 * 5)
        fprintf(log, "WARNING: this case likely exceeds what Discovery can run (2000 CPUs x 48 h limits).\n");
    if (Ra < 0.3 * rac)
        fprintf(log, "NOTE: Ra is far below the estimated onset; the conduction state is expected.\n");
}
