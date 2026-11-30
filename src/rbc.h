/*
 * rbc.h -- shared definitions for the stacked-cylinder Rayleigh-Benard solver.
 *
 * Units: length H (height of ONE cell), free-fall velocity sqrt(g*beta*dT*H),
 * temperature scaled by dT = DeltaT_total / n_cells.  Bottom plate T = +n/2,
 * top plate T = -n/2, so the conduction gradient is -1 everywhere.
 *   du/dt + u.grad u = -grad p + nu lap u + T e_z,  nu = sqrt(Pr/Ra)
 *   dT/dt + u.grad T = kappa lap T,                 kappa = 1/sqrt(Ra Pr)
 *
 * Grid: theta (i, uniform, periodic), r (j, clustered at the sidewall),
 * z (k, clustered at both ends of every cell).  All cells are stored in ONE
 * z-column; interfaces are z-faces where u = 0 but T diffuses continuously.
 *
 * Staggering (1-based interior indices, 0 and N+1 are ghosts/walls):
 *   p, T  at (theta_c i, r_c j, z_c k)
 *   ut    at (theta_f i, r_c j, z_c k)      theta_f[i] = (i-1)*dth
 *   qr    at (theta_c i, r_f j, z_c k)      qr = r*u_r ; r_f[1]=0 (axis), r_f[Nr+1]=R
 *   uz    at (theta_c i, r_c j, z_f k)      z_f[1]=0, z_f[Nz+1]=n_cells
 */
#ifndef RBC_H
#define RBC_H

#include <stdio.h>
#include <stddef.h>

#define RBC_VERSION "0.4"
#define RBC_MAXC 256         /* maximum number of stacked cells */
#define EXIT_WALLTIME 85

#ifdef USE_THREADRANKS
#define RBC_TLS _Thread_local   /* per-"rank" statics in the thread emulation */
#else
#define RBC_TLS
#endif   /* exit code: stopped at wall time, resubmit manually */

typedef struct {
    /* fluid */
    double Ra, Pr;
    /* geometry */
    double aspect;           /* Gamma = D/H */
    int    n_cells;
    /* Interfaces, index p = 0 .. n_cells-2 (p = 0 lies between cell 1 and cell 2).  Each list is
     * given in the input as one value (same for all) or one value per interface; nv_* counts the
     * values that were given, params_finalize() expands them to all entries. */
    int    interface_model[RBC_MAXC];              /* 0 = resolved (grid points inside; ideal thin if thickness 0),
                                                      1 = lumped (one uniform temperature per plate) */
    double interface_thickness[RBC_MAXC];          /* plate thickness, units of H (0 = ideal thin interface) */
    double interface_conductivity_ratio[RBC_MAXC]; /* k_plate / k_ref (reference fluid) */
    double interface_capacity_ratio[RBC_MAXC];     /* (rho c)_plate / (rho c)_ref */
    int    interface_points[RBC_MAXC];             /* grid points across a resolved plate (x refine) */
    int    interface_wall_contact[RBC_MAXC];       /* lumped plates: 1 = rim exchanges heat with a conducting sidewall */
    int    nv_model, nv_thick, nv_lam, nv_cap, nv_pts, nv_contact;
    /* Fluids per cell c = 0 .. n_cells-1, as ratios to the reference fluid that Ra and Pr describe
     * (default 1 = every cell holds the reference fluid). */
    double fluid_viscosity_ratio[RBC_MAXC];        /* nu_c / nu_ref */
    double fluid_diffusivity_ratio[RBC_MAXC];      /* kappa_c / kappa_ref */
    double fluid_expansion_ratio[RBC_MAXC];        /* beta_c / beta_ref */
    double fluid_conductivity_ratio[RBC_MAXC];     /* k_c / k_ref   ((rho c) ratio = k ratio / kappa ratio) */
    int    nv_fnu, nv_fkap, nv_fbeta, nv_fk;
    int    sidewall_conducting;          /* 0 = insulating, 1 = conducting */
    /* grid (Nz_cell: z points per cell, one value or one per cell) */
    int    Nt, Nr, refine;
    int    Nz_cell[RBC_MAXC], nv_nz;
    double z_cluster, r_cluster;
    int    axis_filter;      /* 1 = Fourier-filter high theta modes near the axis */
    int    implicit_diffusion; /* 1 = Crank-Nicolson (ADI, delta form) in r and z */
    double implicit_dt_factor; /* max dt / explicit diffusive dt in implicit mode */
    /* time */
    double t_end, cfl, dt_max, dt_init;
    long   max_steps;        /* safety cap, 0 = none */
    /* stopping */
    double stab_tol, stab_window;
    double t_min_stab;       /* do not test stabilization before this time */
    /* output */
    double xz_interval, snapshot_interval, profile_interval;
    int    timeseries_every;
    int    snapshot_vtk, snapshot_hdf5;
    /* checkpoints */
    long   ckpt_every_steps;
    int    ckpt_keep;
    char   restart[512];     /* "auto", "none" or a checkpoint directory */
    /* initial condition */
    double init_noise;
    unsigned int seed;
    int    skip_subcritical; /* 1 = return conduction solution if Ra < Ra_c(Gamma) */
    /* paths */
    char   run_dir[512];
    char   input_file[512];
} Params;

typedef struct {
    int Nt, Nr, Nz;          /* GLOBAL sizes; Nz = n_cells * Nz_cell (total) */
    int Ntl, ioff;           /* theta planes owned by this rank, global offset (theta slabs) */
    int global;              /* 1 = this Grid describes the whole domain (rank-0 I/O copy) */
    int nx, ny, nz;          /* allocated sizes incl. ghosts: Ntl+2, Nr+2, Nz+2 */
    double R, dth;
    double *rc, *rf, *drf, *drc;   /* sized Nr+2 */
    double *zc, *zf, *dzf, *dzc;   /* sized Nz+2 */
    int    *zwall;           /* zwall[k]=1 if z-face k is a no-slip wall (plate, interface, or in/at a solid plate) */
    int    *cell_of_k;       /* which stacked fluid cell (0-based) owns center k; -1 = solid plate */
    double *lam, *cap;       /* per center k: conductivity and heat-capacity ratio (1 in fluid) */
    double *gz;              /* per z-face: thermal conductance (harmonic mean across fluid/solid faces) */
    int    *kbot, *ktop;     /* per fluid cell c: its bottom face and top face index */
    int     n_cells, Nz_cell, has_solid;   /* Nz_cell: points of cell 1 (all cells when uniform) */
    double  Ztop, qcond;     /* total height; conductive flux of the stack (internal units) */
    /* heterogeneous stacks (solid plates, lumped plates, different fluids) */
    int     hetero;          /* 1 = any plate rows or any fluid ratio != 1: general conduction paths */
    int     has_lumped;      /* 1 = at least one lumped plate */
    double *nuf, *btf;       /* per center k: viscosity and buoyancy factor of its fluid (0 in plates) */
    double *Tside;           /* per center k: conducting-sidewall temperature at zc[k] */
    double  cmaxT, nufmax;   /* largest (lambda/cap) over non-lumped rows; largest viscosity factor */
    int    *lumped_k;        /* per center k: lumped plate index p, or -1 */
    int     nplate;          /* n_cells - 1 */
    int    *pk0, *pk1;       /* per plate p: first and last grid row (pk1 < pk0: ideal thin, no rows) */
    double *pC, *pglo, *pghi, *prim, *pTw;   /* lumped plate p: heat capacity per area (cap*d),
                                                conductances to the fluid below/above, rim exchange
                                                coefficient (0 = none), wall temperature at the rim */
    double *cell_lam, *cell_ra, *cell_pr;    /* per cell: conductivity ratio, nominal Ra and Pr */
} Grid;

typedef struct {
    double *ut, *qr, *uz, *T, *p;
    double *rut, *rqr, *ruz, *rT;      /* RHS at current substep */
    double *out, *oqr, *ouz, *oT;      /* RHS at previous substep (RK3) */
    double *div, *phi;                 /* work */
    double *wr_a, *wr_b, *wt_a, *wt_b, *wz; /* vorticity work arrays */
    size_t n;
} Fields;

#define IDX(g,i,j,k) ((size_t)(((size_t)(k)*(g)->ny + (size_t)(j))*(g)->nx + (size_t)(i)))

void halo_theta(const Grid *G, double *a);
void par_gather(const Grid *G, const double *a, const Grid *Gg, double *g);
void par_gather_rows(const Grid *G, const double *a, int q0, int nq, const Grid *Gg, double *g);
void par_scatter_rows(const Grid *G, double *a, int q0, int nq, const Grid *Gg, const double *g);
void par_scatter(const Grid *G, double *a, const Grid *Gg, const double *g);
void par_theta_lines(const Grid *G, double *a, int jmax, void (*fn)(double *line, int n, int j, void *ctx), void *ctx);

/* par.c (theta-slab decomposition; serial, MPI or thread-emulated ranks) */
void par_init(int *argc, char ***argv);
int  par_default_threads(void);
void par_finalize(void);
int  par_rank(void);
int  par_size(void);
void par_barrier(void);
void par_lock(void);
void par_unlock(void);
void par_block(int n, int P, int r, int *cnt, int *off);
void par_sum(double *v, int n);
void par_max(double *v, int n);
void par_bcast(void *buf, size_t bytes);
void par_alltoallv(const double *sb, const int *sc, const int *sd, double *rb, const int *rc, const int *rd);

/* params.c */
void params_defaults(Params *P);
int  params_read(Params *P, const char *file);
int  params_check(const Params *P, FILE *log);
int  params_finalize(Params *P, FILE *log);    /* check list lengths, expand single values; 0 = ok */
int  params_read_meta(Params *P, const char *file);   /* checkpoint meta.txt (unknown keys ignored) */
int  params_total_nz(const Params *P);
void params_write(const Params *P, FILE *f);
double rac_estimate(double aspect, int conducting);
void feasibility_report(const Params *P, FILE *log);

/* grid.c */
void grid_build(Grid *G, const Params *P, int global);
void grid_free(Grid *G);
double cluster_map(double xi, double alpha);

/* fields.c */
void fields_alloc(Fields *F, const Grid *G);
void fields_free(Fields *F);
void fields_init(Fields *F, const Grid *G, const Params *P);
void bc_periodic(const Grid *G, double *a);
void bc_velocity(const Grid *G, Fields *F);
void bc_temperature(const Grid *G, const Params *P, double *T);
double T_bottom(const Params *P);
double T_top(const Params *P);
double T_sidewall(const Params *P, double z);
double T_conduction(const Params *P, double z);

/* eigen.c */
int  tridiag_eig(int n, double *d, double *e, double *z);
void thomas(int n, const double *a, const double *b, const double *c, double *x, double *w);

/* poisson.c */
void poisson_init(const Grid *G);
void poisson_solve(const Grid *G, double *rhs_phi);
void poisson_free(void);

/* operators.c */
void compute_divergence(const Grid *G, const Fields *F, double *div);
double max_abs_div(const Grid *G, const Fields *F);
void rhs_temperature(const Grid *G, const Params *P, const Fields *F, double *rT);
void rhs_momentum(const Grid *G, const Params *P, Fields *F);
void axis_filter(const Grid *G, double *a, int stagger_r);
int  axis_filter_mmax(const Grid *G, double r);

/* implicit.c */
void implicit_correct(const Grid *G, const Params *P, double *d, int field, double alpha_dt);
void implicit_apply_L(const Grid *G, const Params *P, const double *x, double *out, int field);

/* timestep.c */
double compute_dt(const Grid *G, const Params *P, const Fields *F);
void rk3_step(const Grid *G, const Params *P, Fields *F, double dt);
void init_pressure(const Grid *G, Fields *F);
extern RBC_TLS double g_tim[4];

/* diagnostics.c */
typedef struct {
    double t;
    double nu_hot, nu_cold, nu_vol, ke, divmax;
    double *ra_eff;        /* per cell */
} Diag;
void diag_compute(const Grid *G, const Params *P, const Fields *F, Diag *D);
double interface_mean_T(const Grid *G, const Fields *F, int kface);
void   lumped_rhs(const Grid *G, const Params *P, const double *T, double *out);
void   lumped_make_uniform(const Grid *G, double *T);
void   cell_fluxes(const Grid *G, const Params *P, const Fields *F, const Diag *D, double *out);
void   horizontal_mean_T(const Grid *G, const Fields *F, double *Tz);
typedef struct {
    int n, cap;
    double *t, *nh, *nc;
} StabHist;
void stab_push(StabHist *S, double t, double nh, double nc);
int  stab_check(const StabHist *S, const Params *P, double t, double *relchange);

/* output.c */
void output_profile(const Grid *G, const Params *P, const Fields *F, double t, const char *tag);
void output_xz(const Grid *G, const Params *P, const Fields *F, double t, const char *tag);
void output_snapshot(const Grid *G, const Params *P, const Fields *F, double t, int n);
void ensure_dir(const char *path);

/* checkpoint.c */
extern volatile int g_walltime_signal;
void checkpoint_install_signal(void);
int  checkpoint_write(const Grid *G, const Params *P, const Fields *F, double t, long step,
                      double dt, const StabHist *S);
int  checkpoint_read(const Grid *G, const Params *P, Fields *F, double *t, long *step,
                     double *dt, StabHist *S, const char *dir);
int  checkpoint_find_latest(const Params *P, char *out, size_t n);
int  checkpoint_read_global(const Grid *G, Fields *F, double *t, long *step, double *dt, StabHist *S, const char *dir);
const Grid *global_grid(const Params *P);
/* regrid.c */
int  regrid_from_checkpoint(const Grid *Gn, const Params *Pn, Fields *Fn, const char *dir,
                            double *t, long *step, double *dt, StabHist *S);
void project_velocity(const Grid *G, Fields *F);

#endif
