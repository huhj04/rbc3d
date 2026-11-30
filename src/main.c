/* main.c -- setup, time loop, stopping logic.
 * Stops when (1) Nu stabilizes, (2) the wall time is reached (checkpoint, exit 85,
 * resubmit manually), or (3) t_end is reached.  Usage:  rbc input.in */
#include "rbc.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <sys/stat.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define G_MAXRANKS(P) ((P).Nt * (P).refine / 2 < params_total_nz(&(P)) ? (P).Nt * (P).refine / 2 : params_total_nz(&(P)))
int rbc_run(int argc, char **argv);
static int g_default_threads = 0;

static FILE *open_append(const char *dir, const char *name, const char *header)
{
    char fn[1300]; struct stat st;
    ensure_dir(dir);
    snprintf(fn, sizeof fn, "%s/%s", dir, name);
    int exists = (stat(fn, &st) == 0 && st.st_size > 0);
    FILE *f = fopen(fn, "a");
    if (f && !exists) fputs(header, f);
    return f;
}

static void final_outputs(const Grid *G, const Params *P, const Fields *F, double t, int nsnap)
{
    output_profile(G, P, F, t, "final");
    output_xz(G, P, F, t, "final");
    output_snapshot(G, P, F, t, nsnap);
}

static void write_status(const Params *P, const char *reason, double t, long step, int code)
{
    char fn[1100]; snprintf(fn, sizeof fn, "%s/STATUS", P->run_dir);
    FILE *f = fopen(fn, "w"); if (!f) return;
    fprintf(f, "reason = %s\ntime = %.10g\nstep = %ld\nexit_code = %d\n", reason, t, step, code);
    if (code == EXIT_WALLTIME)
        fprintf(f, "note = stopped at the wall time; resubmit the same job script to continue (restart = auto)\n");
    fclose(f);
}

#ifdef USE_THREADRANKS
int rbc_main(int argc, char **argv)          /* main() is the thread-rank driver in par.c */
#else
int main(int argc, char **argv)
#endif
{
    par_init(&argc, &argv);
    g_default_threads = par_default_threads();
    int code_ = rbc_run(argc, argv);
    par_finalize();
    return code_;
}

int rbc_run(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: %s input.in\n", argv[0]); return 2; }
    int root = (par_rank() == 0);
    Params P; params_defaults(&P);
    if (params_read(&P, argv[1])) return 2;
    ensure_dir(P.run_dir);
    char dir[1100]; snprintf(dir, sizeof dir, "%s/log", P.run_dir);
    FILE *log = root ? open_append(dir, "run.log", "") : fopen("/dev/null", "w");
    if (!log) log = stderr;
    time_t now = time(NULL);
    fprintf(log, "==== rbc %s started %s", RBC_VERSION, ctime(&now));
#ifdef _OPENMP
    fprintf(log, "OpenMP threads per rank: %d%s\n", omp_get_max_threads(),
            g_default_threads ? " (OMP_NUM_THREADS not set: default = Slurm cpus-per-task, else at most 4)" : "");
#endif
    if (params_finalize(&P, log) || params_check(&P, log)) { fprintf(log, "invalid parameters, stopping\n"); fflush(log); return 2; }
    params_write(&P, log);
    feasibility_report(&P, log);
    fprintf(log, "ranks: %d (theta-slab decomposition)\n", par_size());
    if (par_size() > G_MAXRANKS(P)) { fprintf(log, "ERROR: too many ranks: need ranks <= min(Nt, Nt/2+1, Nz)\n"); fflush(log); return 2; }
    fflush(log);

    Grid G; grid_build(&G, &P, 0);
    if (P.nv_nz > 1) fprintf(log, "grid: Nt=%d Nr=%d Nz=%d (%d cells, Nz_cell per cell as listed), R=%g, min dr=%.3g (wall) max dr=%.3g, min dz=%.3g\n",
            G.Nt, G.Nr, G.Nz, G.n_cells, G.R, G.drf[G.Nr], G.drf[1], G.dzf[1]);
    else fprintf(log, "grid: Nt=%d Nr=%d Nz=%d (%d cells x %d), R=%g, min dr=%.3g (wall) max dr=%.3g, min dz=%.3g\n",
            G.Nt, G.Nr, G.Nz, G.n_cells, G.Nz_cell, G.R, G.drf[G.Nr], G.drf[1], G.dzf[1]);
    if (G.hetero) {
        for (int c = 0; c < G.n_cells; c++)
            fprintf(log, "  cell %d: nominal Ra = %.4g, Pr = %.4g (fluid ratios nu %g, kappa %g, beta %g, k %g)\n", c + 1,
                    G.cell_ra[c], G.cell_pr[c], P.fluid_viscosity_ratio[c], P.fluid_diffusivity_ratio[c],
                    P.fluid_expansion_ratio[c], P.fluid_conductivity_ratio[c]);
        for (int p = 0; p < G.nplate; p++) {
            const char *kind = P.interface_model[p] ? "lumped plate" : (P.interface_thickness[p] > 0 ? "resolved plate" : "ideal thin interface");
            fprintf(log, "  interface %d: %s", p + 1, kind);
            if (P.interface_thickness[p] > 0)
                fprintf(log, ", thickness %g, conductivity ratio %g, capacity ratio %g", P.interface_thickness[p],
                        P.interface_conductivity_ratio[p], P.interface_capacity_ratio[p]);
            if (P.interface_model[p]) fprintf(log, ", heat capacity per area %.4g, wall contact %s", G.pC[p],
                                              G.prim[p] > 0 ? "yes" : "no");
            fprintf(log, "\n");
            if (P.interface_model[p] && G.prim[p] > 0 && G.prim[p] > 10 * (G.pglo[p] + G.pghi[p]))
                fprintf(log, "  NOTE: interface %d: the plate rim exchanges heat with the ideal conducting sidewall much faster than with the "
                        "fluid, so the plate stays near the wall temperature (%.4g normalized). Set interface_wall_contact = 0 for a plate "
                        "insulated from the wall.\n", p + 1, (G.pTw[p] - T_top(&P)) / (T_bottom(&P) - T_top(&P)));
        }
        fprintf(log, "  conductive heat flux of the stack (Nu normalization): %.6g of the uniform-stack value\n", G.qcond);
    }
    Fields F; fields_alloc(&F, &G);
    StabHist S = {0}, K = {0};
    Diag D; D.ra_eff = calloc(G.n_cells, sizeof(double));
    double t = 0, dt = P.dt_init; long step = 0;

    int restarted = 0, regridded = 0;
    char ck[1100] = "";
    if (!strcmp(P.restart, "auto")) { if (checkpoint_find_latest(&P, ck, sizeof ck) == 0) restarted = 1; }
    else if (strcmp(P.restart, "none")) { snprintf(ck, sizeof ck, "%s", P.restart); restarted = 1; }
    if (restarted) {
        int e = checkpoint_read(&G, &P, &F, &t, &step, &dt, &S, ck);
        if (e == -2) {
            fprintf(log, "checkpoint grid differs from the input grid: interpolating onto the new grid\n");
            const Grid *Gg = global_grid(&P);
            Fields Fg; S.n = 0;
            if (root) { fields_alloc(&Fg, Gg); e = regrid_from_checkpoint(Gg, &P, &Fg, ck, &t, &step, &dt, &S); }
            par_bcast(&e, sizeof e);
            if (!e) {
                double hdr[3] = { t, (double)step, dt }; par_bcast(hdr, sizeof hdr);
                t = hdr[0]; step = (long)hdr[1]; dt = hdr[2];
                double *loc[5] = { F.ut, F.qr, F.uz, F.T, F.p };
                for (int q = 0; q < 5; q++) {
                    double *src = NULL;
                    if (root) { double *ga[5] = { Fg.ut, Fg.qr, Fg.uz, Fg.T, Fg.p }; src = ga[q]; }
                    par_scatter(&G, loc[q], Gg, src);
                }
            }
            if (root) fields_free(&Fg);
            lumped_make_uniform(&G, F.T);
            S.n = 0;              /* stabilization history restarts on the new grid */
            regridded = 1;
        }
        if (e) { fprintf(log, "ERROR: cannot read checkpoint %s (code %d)\n", ck, e); fflush(log); return 3; }
        bc_temperature(&G, &P, F.T); bc_velocity(&G, &F);
        fprintf(log, "restarted from %s at t=%.6g step=%ld\n", ck, t, step);
    } else {
        fields_init(&F, &G, &P);
        if (P.skip_subcritical && P.Ra < 0.3 * rac_estimate(P.aspect, P.sidewall_conducting)) {
            fprintf(log, "Ra far below onset: returning the conduction solution without time stepping (Nu = 1)\n");
            for (size_t q = 0; q < F.n; q++) F.ut[q] = F.qr[q] = F.uz[q] = 0;
            for (int k = 1; k <= G.Nz; k++) for (int j = 1; j <= G.Nr; j++) for (int i = 1; i <= G.Ntl; i++)
                F.T[IDX(&G, i, j, k)] = T_conduction(&P, G.zc[k]);
            bc_temperature(&G, &P, F.T);
            final_outputs(&G, &P, &F, 0.0, 0);
            if (root) write_status(&P, "subcritical (conduction solution)", 0.0, 0, 0);
            return 0;
        }
    }
    poisson_init(&G);
    if (!restarted) init_pressure(&G, &F);
    if (regridded) project_velocity(&G, &F);
    checkpoint_install_signal();

    char tsdir[1100]; snprintf(tsdir, sizeof tsdir, "%s/timeseries", P.run_dir);
    FILE *fnu = !root ? fopen("/dev/null", "w") : open_append(tsdir, "nusselt.dat", "# t  Nu_hot  Nu_cold  Nu_vol  KE  dt  max|div|\n");
    char hdr[256] = "# t  Ra_eff[cell 1 (bottom)] ... Ra_eff[cell N (top)]\n";
    FILE *fra = !root ? fopen("/dev/null", "w") : open_append(tsdir, "ra_eff.dat", hdr);
    char hdc[512] = "# per cell c = 1..N, 5 columns each: T_bottom T_top (normalized 0..1)  q_bottom q_top (heat flux through the\n"
                    "# cell's bottom and top face / conductive flux of the stack; cell 1 q_bottom = Nu_hot, cell N q_top = Nu_cold)\n"
                    "# Nu_cell (mean flux / the cell's own conductive flux k_c (T_bottom - T_top) / H).  First column: t\n";
    FILE *fce = !root ? fopen("/dev/null", "w") : open_append(tsdir, "cells.dat", hdc);
    double *cf = calloc(5 * G.n_cells, sizeof(double));

    double t_next_xz = P.xz_interval > 0 ? (floor(t / P.xz_interval) + 1) * P.xz_interval : 1e300;
    double t_next_sn = P.snapshot_interval > 0 ? (floor(t / P.snapshot_interval) + 1) * P.snapshot_interval : 1e300;
    double t_next_pr = P.profile_interval > 0 ? (floor(t / P.profile_interval) + 1) * P.profile_interval : 1e300;
    int nsnap = P.snapshot_interval > 0 ? (int)floor(t / P.snapshot_interval) + 1 : 1;
    const char *reason = NULL; int code = 0; long last_ckpt = -1;
    double wall0 = (double)time(NULL);

    while (1) {
        dt = compute_dt(&G, &P, &F);
        if (step < 20) dt = fmin(dt, P.dt_init * (1 + step));
        if (t + dt > P.t_end) dt = P.t_end - t;
        if (dt <= 0) { reason = "end time reached"; break; }
        rk3_step(&G, &P, &F, dt);
        t += dt; step++;

        if (step % P.timeseries_every == 0 || t >= P.t_end) {
            diag_compute(&G, &P, &F, &D);
            if (!isfinite(D.nu_hot) || !isfinite(D.ke) || D.ke > 1e4) {   /* KE is O(1) in free-fall units */
                fprintf(log, "ERROR: solution blew up at t=%g step=%ld (lower cfl or refine grid)\n", t, step);
                reason = "diverged"; code = 4; break;
            }
            fprintf(fnu, "%.10e %.10e %.10e %.10e %.6e %.4e %.3e\n", t, D.nu_hot, D.nu_cold, D.nu_vol, D.ke, dt, D.divmax);
            fprintf(fra, "%.10e", t);
            for (int c = 0; c < G.n_cells; c++) fprintf(fra, " %.8e", D.ra_eff[c]);
            fprintf(fra, "\n");
            cell_fluxes(&G, &P, &F, &D, cf);
            fprintf(fce, "%.10e", t);
            for (int q = 0; q < 5 * G.n_cells; q++) fprintf(fce, " %.8e", cf[q]);
            fprintf(fce, "\n");
            stab_push(&S, t, D.nu_hot, D.nu_cold);
            stab_push(&K, t, D.ke + 1e-300, D.ke + 1e-300);
            double rel, relk;
            int ok_nu = stab_check(&S, &P, t, &rel);
            int ok_ke = (D.ke < 1e-14) || stab_check(&K, &P, t, &relk);
            if (ok_nu && ok_ke) { reason = "Nusselt number stabilized"; break; }
        }
        if (t >= t_next_xz) { char tag[64]; snprintf(tag, sizeof tag, "t%011.4f", t); output_xz(&G, &P, &F, t, tag); t_next_xz += P.xz_interval; }
        if (t >= t_next_pr) { char tag[64]; snprintf(tag, sizeof tag, "t%011.4f", t); output_profile(&G, &P, &F, t, tag); t_next_pr += P.profile_interval; }
        if (t >= t_next_sn) { output_snapshot(&G, &P, &F, t, nsnap++); t_next_sn += P.snapshot_interval; }
        if (step % P.ckpt_every_steps == 0) {
            last_ckpt = step;
            if (checkpoint_write(&G, &P, &F, t, step, dt, &S))
                fprintf(log, "WARNING: checkpoint at step %ld could NOT be written (disk full or quota exceeded?). "
                        "The previous checkpoint is kept; free space in %s.\n", step, P.run_dir);
            fflush(fnu); fflush(fra); fflush(fce); fflush(log);
        }
        double wsig = g_walltime_signal; par_max(&wsig, 1);   /* all ranks stop together */
        if (wsig > 0) { reason = "wall time reached"; code = EXIT_WALLTIME; break; }
        if (P.max_steps > 0 && step >= P.max_steps) { reason = "max_steps reached"; break; }
        if (t >= P.t_end) { reason = "end time reached"; break; }
        if (step % 1000 == 0) {
            fprintf(log, "step %ld t=%.5g dt=%.3e Nu_hot=%.5g Nu_cold=%.5g Nu_vol=%.5g KE=%.3e (%.0f s)"
                    "  [time: rhs %.0f%%, update %.0f%%, pressure %.0f%%, filter %.0f%%]\n",
                    step, t, dt, D.nu_hot, D.nu_cold, D.nu_vol, D.ke, (double)time(NULL) - wall0,
                    100 * g_tim[0] / (g_tim[0] + g_tim[1] + g_tim[2] + g_tim[3] + 1e-30),
                    100 * g_tim[1] / (g_tim[0] + g_tim[1] + g_tim[2] + g_tim[3] + 1e-30),
                    100 * g_tim[2] / (g_tim[0] + g_tim[1] + g_tim[2] + g_tim[3] + 1e-30),
                    100 * g_tim[3] / (g_tim[0] + g_tim[1] + g_tim[2] + g_tim[3] + 1e-30));
            fflush(log); fflush(fnu); fflush(fra); fflush(fce);
        }
    }
    fflush(fnu); fflush(fra); fflush(fce);
    if (step != last_ckpt && checkpoint_write(&G, &P, &F, t, step, dt, &S))   /* skip if just written */
        fprintf(log, "WARNING: final checkpoint could NOT be written (disk full or quota exceeded?). "
                "A restart would continue from the previous checkpoint; free space in %s.\n", P.run_dir);
    if (code == 0) final_outputs(&G, &P, &F, t, nsnap);
    diag_compute(&G, &P, &F, &D);
    fprintf(log, "STOP: %s at t=%.6g step=%ld. Nu_hot=%.6g Nu_cold=%.6g Nu_vol=%.6g\n",
            reason, t, step, D.nu_hot, D.nu_cold, D.nu_vol);
    {
        double tt = g_tim[0] + g_tim[1] + g_tim[2] + g_tim[3] + 1e-30;
        fprintf(log, "time per step %.3g s: rhs %.0f%%, update/implicit %.0f%%, pressure %.0f%%, axis filter %.0f%%\n",
                tt / (step > 0 ? step : 1), 100 * g_tim[0] / tt, 100 * g_tim[1] / tt, 100 * g_tim[2] / tt, 100 * g_tim[3] / tt);
    }
    if (code == EXIT_WALLTIME) fprintf(log, "Checkpoint written. Resubmit the job to continue.\n");
    if (root) write_status(&P, reason, t, step, code);
    fclose(fnu); fclose(fra); fclose(fce); free(cf);
    if (log != stderr) fclose(log);
    poisson_free(); fields_free(&F); grid_free(&G); free(D.ra_eff);
    return code;
}
