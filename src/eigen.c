/* eigen.c -- small dense helpers: symmetric tridiagonal eigensolver (implicit QL,
 * after EISPACK tql2 / Numerical Recipes tqli) and the Thomas algorithm.
 * No LAPACK dependency. */
#include "rbc.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

static double pythag(double a, double b)
{
    double aa = fabs(a), ab = fabs(b);
    if (aa > ab) return aa * sqrt(1.0 + (ab / aa) * (ab / aa));
    return ab == 0.0 ? 0.0 : ab * sqrt(1.0 + (aa / ab) * (aa / ab));
}

/* d[0..n-1] diagonal (out: eigenvalues), e[0..n-2] off-diagonal (destroyed),
 * z[n*n] out: eigenvectors in COLUMNS, z[row*n + col]. Returns 0 on success. */
int tridiag_eig(int n, double *d0, double *e0, double *z)
{
    double *d = malloc((n + 1) * sizeof(double)), *e = malloc((n + 1) * sizeof(double));
    for (int i = 1; i <= n; i++) d[i] = d0[i - 1];
    for (int i = 1; i < n; i++) e[i] = e0[i - 1];   /* e[i] couples i, i+1 */
    e[n] = 0.0;
    memset(z, 0, (size_t)n * n * sizeof(double));
    for (int i = 0; i < n; i++) z[i * n + i] = 1.0;
#define Z(r, c) z[((r) - 1) * n + ((c) - 1)]
    for (int l = 1; l <= n; l++) {
        int iter = 0, m;
        do {
            for (m = l; m <= n - 1; m++) {
                double dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) <= 1e-15 * dd) break;
            }
            if (m != l) {
                if (iter++ == 60) { free(d); free(e); return -1; }
                double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
                double r = pythag(g, 1.0);
                g = d[m] - d[l] + e[l] / (g + (g >= 0 ? fabs(r) : -fabs(r)));
                double s = 1.0, c = 1.0, p = 0.0;
                int i;
                for (i = m - 1; i >= l; i--) {
                    double f = s * e[i], b = c * e[i];
                    e[i + 1] = (r = pythag(f, g));
                    if (r == 0.0) { d[i + 1] -= p; e[m] = 0.0; break; }
                    s = f / r; c = g / r;
                    g = d[i + 1] - p;
                    r = (d[i] - g) * s + 2.0 * c * b;
                    d[i + 1] = g + (p = s * r);
                    g = c * r - b;
                    for (int k = 1; k <= n; k++) {
                        f = Z(k, i + 1);
                        Z(k, i + 1) = s * Z(k, i) + c * f;
                        Z(k, i) = c * Z(k, i) - s * f;
                    }
                }
                if (r == 0.0 && i >= l) continue;
                d[l] -= p; e[l] = g; e[m] = 0.0;
            }
        } while (m != l);
    }
#undef Z
    for (int i = 1; i <= n; i++) d0[i - 1] = d[i];
    free(d); free(e);
    return 0;
}

/* Solve tridiagonal a[i] x[i-1] + b[i] x[i] + c[i] x[i+1] = x[i] (in place). */
void thomas(int n, const double *a, const double *b, const double *c, double *x, double *w)
{
    double bet = b[0];
    x[0] /= bet;
    for (int i = 1; i < n; i++) {
        w[i] = c[i - 1] / bet;
        bet = b[i] - a[i] * w[i];
        x[i] = (x[i] - a[i] * x[i - 1]) / bet;
    }
    for (int i = n - 2; i >= 0; i--) x[i] -= w[i + 1] * x[i + 1];
}
