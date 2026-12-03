"""
toy-model figures for filter_memo.tex (the slope + intercept version of the filter, filter.py).

everything here is one phase-space dimension. the closed-form fit in grid_fit() is the
same algebra as filter._closed_form_one_loc, re-implemented so this script doesn't need
stream data, agama or viamock. it also returns the slope and intercept uncertainties
(sig_m, sig_b), which filter.py doesn't store. check_against_brute_force() checks it
against a direct least-squares fit and a numerical integral over (m, b).

run from anywhere:  python make_figures.py
writes figs/fig*.pdf next to this file, and prints the numbers quoted in the memo.
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm
from matplotlib.patches import Ellipse
from scipy.special import logsumexp, log_ndtr, ndtri_exp
from scipy.stats import norm

here = os.path.dirname(os.path.abspath(__file__))
for cand in (os.path.join(here, '..', 'vedant.mplstyle'),
             os.path.join(here, '..', '..', 'vedant.mplstyle'),
             os.path.join(here, '..', '..', 'scripts', 'vedant.mplstyle')):
    if os.path.exists(cand):
        plt.style.use(cand)
        break
plt.rcParams['lines.linewidth'] = 2
figdir = os.path.join(here, 'figs')
os.makedirs(figdir, exist_ok=True)

C_MODEL = 'mediumseagreen'   # same colour as the wiggles in filter.py
C_LINE = 'cornflowerblue'
C_TAIL = 'tomato'


# ---------------------------------------------------------------- the machinery
def generic_signal(x, A, w, loc=0.0, m=0.0, b=0.0):
    """the 1/x wiggle (extrema +-A at loc -+ w) plus the line m (x - loc) + b."""
    xc = x - loc
    return 2*w*A*xc / (xc**2 + w**2) + m*xc + b


def grid_fit(x, y, err, l, w_grid, sig_grid, W):
    """
    the closed-form fit at one l for every (w, sig), as in filter._closed_form_one_loc.
    window |x - l| < W, sigma_i^2 = sig^2 + err_i^2. every output is (n_w, n_sig).
    besides filter.py's outputs it returns sig_m, sig_b (marginal uncertainties of the
    slope and intercept, from the full 3x3 covariance) and Suu (the sum without the line).
    """
    sel = np.abs(x - l) < W
    xc, yy, e2 = x[sel] - l, y[sel], err[sel]**2
    s2 = sig_grid[:, None]**2 + e2[None, :]                   # (n_sig, n)
    iv = 1/s2
    u = generic_signal(xc[None, :], 1.0, w_grid[:, None])     # (n_w, n)
    S11, Sx1, Sxx = iv.sum(1), iv @ xc, iv @ xc**2
    S1y, Sxy, Syy = iv @ yy, iv @ (xc*yy), iv @ yy**2
    Suu, Suy = u**2 @ iv.T, u @ (iv*yy).T
    Su1, Sux = u @ iv.T, u @ (iv*xc).T
    det = S11*Sxx - Sx1**2
    m0, b0 = (S11*Sxy - Sx1*S1y)/det, (Sxx*S1y - Sx1*Sxy)/det
    cm, cb = (S11*Sux - Sx1*Su1)/det, (Sxx*Su1 - Sx1*Sux)/det
    Suu_eff = Suu - (Sux*cm + Su1*cb)
    Suy_eff = Suy - (Sux*m0 + Su1*b0)
    A = Suy_eff/Suu_eff
    sig_A = 1/np.sqrt(Suu_eff)
    lnL_null = -0.5*(Syy - m0*Sxy - b0*S1y) - 0.5*np.sum(np.log(2*np.pi*s2), axis=1)
    lnL_max = lnL_null + 0.5*Suy_eff**2/Suu_eff
    return dict(A=A, sig_A=sig_A, m=m0 - A*cm, b=b0 - A*cb,
                sig_m=np.sqrt(S11/det + cm**2*sig_A**2),
                sig_b=np.sqrt(Sxx/det + cb**2*sig_A**2),
                cov_Am=-cm*sig_A**2, cov_Ab=-cb*sig_A**2,
                lnL_max=lnL_max, lnL_null=np.broadcast_to(lnL_null, A.shape),
                lnL_marg=lnL_max + np.log(2*np.pi) - 0.5*np.log(det),
                Suu=Suu, Suu_eff=Suu_eff, n=sel.sum())


def log_weights(fit, w_grid, w_prior='flat'):
    """mixture weights ln W_j over the (w, sig) grid, as filter.mixture_weights."""
    lnW = fit['lnL_marg'] + np.log(fit['sig_A'])
    if w_prior == 'log':
        lnW = lnW - np.log(w_grid)[:, None]
    return lnW - logsumexp(lnW)


def z_from_mixture(lnW, a, s):
    """z = Phi^-1(P_plus), from the smaller tail, in logs (as filter.marginal_A)."""
    lnPp = logsumexp(lnW + log_ndtr(a/s))
    lnPm = logsumexp(lnW + log_ndtr(-a/s))
    return -ndtri_exp(lnPm) if lnPm < lnPp else ndtri_exp(lnPp)


def mix_pdf(ax_vals, lnW, mu, s):
    W, mu, s = np.exp(lnW).ravel(), mu.ravel(), s.ravel()
    return W @ norm.pdf(ax_vals[None, :], mu[:, None], s[:, None])


def check_against_brute_force(x, y, err, l, w, sig, W):
    """grid_fit vs np.linalg (A, m, b, covariance) and a numerical (m, b) integral."""
    f = grid_fit(x, y, err, l, np.array([w]), np.array([sig]), W)
    sel = np.abs(x - l) < W
    xc, yy, sd = x[sel] - l, y[sel], np.sqrt(sig**2 + err[sel]**2)
    X = np.column_stack([generic_signal(xc, 1.0, w), xc, np.ones(len(xc))])
    F = (X/sd[:, None]**2).T @ X
    th = np.linalg.solve(F, (X/sd[:, None]**2).T @ yy)
    C = np.linalg.inv(F)
    lnL = lambda t: np.sum(-0.5*(yy - X @ t)**2/sd**2 - 0.5*np.log(2*np.pi*sd**2))
    # integrate L(A_hat, m, b) over (m, b) on a fine grid, +-8 sigma (conditional widths)
    sm, sb = 1/np.sqrt(F[1, 1]), 1/np.sqrt(F[2, 2])
    mm = np.linspace(th[1] - 8*sm, th[1] + 8*sm, 401)
    bb = np.linspace(th[2] - 8*sb, th[2] + 8*sb, 401)
    vals = np.array([[lnL(np.array([th[0], m_, b_])) for b_ in bb] for m_ in mm])
    lnint = logsumexp(vals) + np.log((mm[1]-mm[0])*(bb[1]-bb[0]))
    diffs = dict(A=th[0] - f['A'][0, 0], m=th[1] - f['m'][0, 0], b=th[2] - f['b'][0, 0],
                 sig_A=np.sqrt(C[0, 0]) - f['sig_A'][0, 0], sig_m=np.sqrt(C[1, 1]) - f['sig_m'][0, 0],
                 sig_b=np.sqrt(C[2, 2]) - f['sig_b'][0, 0],
                 lnL_max=lnL(th) - f['lnL_max'][0, 0], lnL_marg=lnint - f['lnL_marg'][0, 0])
    print("brute-force check: " + ", ".join("%s %.1e" % kv for kv in diffs.items()))


# ================================================== fig 1: the closed form, one grid point
rng = np.random.default_rng(3)
N, W1, l1, w1, A1, m1, b1, sig1 = 250, 10.0, 0.0, 2.0, 0.06, 0.012, 0.10, 0.15
x = rng.uniform(l1 - W1, l1 + W1, N)
err = np.zeros(N)
y = generic_signal(x, A1, w1, l1, m1, b1) + rng.normal(0, sig1, N)
check_against_brute_force(x, y, err, l1, w1, sig1, W1)
f1 = grid_fit(x, y, err, l1, np.array([w1]), np.array([sig1]), W1)
g = {k: v[0, 0] for k, v in f1.items() if np.ndim(v) == 2}
sig_A_cond = 1/np.sqrt(g['Suu'])
print("fig1: A = %.4f +- %.4f (m, b fixed: +- %.4f), m = %.4f +- %.4f, b = %.4f +- %.4f, z = %.2f"
      % (g['A'], g['sig_A'], sig_A_cond, g['m'], g['sig_m'], g['b'], g['sig_b'], g['A']/g['sig_A']))

fig, axs = plt.subplots(1, 4, figsize=[26, 5.8])
ax = axs[0]
xs = np.linspace(l1 - W1, l1 + W1, 500)
ax.scatter(x, y, c='k', s=10, lw=0)
ax.plot(xs, generic_signal(xs, A1, w1, l1, m1, b1), c='grey', ls='--', lw=1.5, label='true')
ax.plot(xs, generic_signal(xs, g['A'], w1, l1, g['m'], g['b']), c=C_MODEL, label='best wiggle + line')
ax.plot(xs, g['m']*(xs - l1) + g['b'], c=C_MODEL, ls=':', lw=1.5, label='its line')
# best line with no wiggle
sel = np.abs(x - l1) < W1
pl = np.polyfit(x[sel] - l1, y[sel], 1)
ax.plot(xs, np.polyval(pl, xs - l1), c=C_LINE, lw=1.5, label='best line, no wiggle')
ax.set_xlabel(r'$x$ [deg]')
ax.set_ylabel(r'$y_i$')
ax.legend(loc='upper left', fontsize=13)
ax.set_title('(a) data and the two fits', fontsize=19)

# (b) the template, and the part of it a line can't mimic
ax = axs[1]
xd = np.sort(x[sel]) - l1
for w_, c_ in ((0.7, 'k'), (2.0, C_MODEL), (6.0, 'darkorange')):
    uu = generic_signal(xd, 1.0, w_)
    p = np.polyfit(xd, uu, 1)                       # equal weights: sigma_i = sig
    up = uu - np.polyval(p, xd)
    frac = np.sqrt(np.sum(up**2)/np.sum(uu**2))
    ax.plot(xd, uu, c=c_, lw=1, ls='--')
    ax.plot(xd, up, c=c_, lw=2.2, label=r'$w=%.1f$: $\sqrt{S^{\rm eff}_{uu}/S_{uu}}=%.2f$' % (w_, frac))
ax.axhline(0, c='grey', lw=0.6)
ax.set_xlabel(r'$x - l$ [deg]')
ax.set_ylabel(r'template')
ax.legend(loc='lower right', fontsize=12)
ax.set_title(r'(b) $u$ (dashed) and $u_\perp$ (solid)', fontsize=19)

# (c) the (A, m) plane, b marginalised: the joint gaussian
ax = axs[2]
cAm = np.array([[g['sig_A']**2, g['cov_Am']], [g['cov_Am'], g['sig_m']**2]])
evals, evecs = np.linalg.eigh(cAm)
ang = np.degrees(np.arctan2(evecs[1, 1], evecs[0, 1]))
for nsig, ls in ((1, '-'), (2, '--')):
    # 2-d contours enclosing 39% / 86%: delta chi^2 = nsig^2 along any 1-d projection
    ax.add_patch(Ellipse((g['A'], g['m']), 2*nsig*np.sqrt(evals[1]), 2*nsig*np.sqrt(evals[0]),
                         angle=ang, fill=False, ec='k', ls=ls, lw=1.5))
AA = np.linspace(g['A'] - 3*g['sig_A'], g['A'] + 3*g['sig_A'], 50)
ax.plot(AA, g['m'] + g['cov_Am']/g['sig_A']**2*(AA - g['A']), c=C_MODEL, lw=2,
        label=r'profile: best $m$ at each $A$')
ax.axhline(g['m'], c=C_TAIL, lw=1.5, ls=':', label=r'conditional: $m$ fixed at $\hat m$')
ax.plot(g['A'], g['m'], 'k+', ms=12)
ax.set_xlim(AA[0], AA[-1])
ax.set_ylim(g['m'] - 3*g['sig_m'], g['m'] + 3*g['sig_m'])
ax.set_xlabel(r'$A$')
ax.set_ylabel(r'$m$ [per deg]')
ax.legend(loc='upper right', fontsize=12)
ax.set_title(r'(c) $\ln L(A, m)$, $b$ integrated out', fontsize=19)

# (d) 1-d curves in A, all by brute force from the residual sums
ax = axs[3]
xc, yy = x[sel] - l1, y[sel]
uu = generic_signal(xc, 1.0, w1)
s2 = sig1**2
Aax = np.linspace(g['A'] - 4.5*g['sig_A'], g['A'] + 4.5*g['sig_A'], 241)
mm = np.linspace(g['m'] - 8*g['sig_m'], g['m'] + 8*g['sig_m'], 161)
bb = np.linspace(g['b'] - 8*g['sig_b'], g['b'] + 8*g['sig_b'], 161)
Mg, Bg = np.meshgrid(mm, bb, indexing='ij')
lnL_marg_A, lnL_prof_A, lnL_cond_A = [], [], []
Sxx, Sx1, S11 = np.sum(xc**2)/s2, np.sum(xc)/s2, len(xc)/s2
for A_ in Aax:
    r = yy - A_*uu
    Srr, Sxr, S1r = np.sum(r*r)/s2, np.sum(xc*r)/s2, np.sum(r)/s2
    chi2 = Srr - 2*Mg*Sxr - 2*Bg*S1r + Mg**2*Sxx + 2*Mg*Bg*Sx1 + Bg**2*S11   # exact expansion
    lnLg = -0.5*chi2
    lnL_marg_A.append(logsumexp(lnLg))
    lnL_prof_A.append(lnLg.max())
    lnL_cond_A.append(-0.5*np.sum((r - g['m']*xc - g['b'])**2)/s2)
dA = Aax[1] - Aax[0]
for arr, c_, ls, lab in ((lnL_marg_A, 'k', '-', r'marginal over $(m,b)$'),
                         (lnL_prof_A, C_MODEL, '--', r'profile over $(m,b)$'),
                         (lnL_cond_A, C_TAIL, ':', r'$(m,b)$ fixed at best')):
    arr = np.array(arr)
    p = np.exp(arr - logsumexp(arr))/dA
    sd = np.sqrt(np.sum(p*(Aax - np.sum(p*Aax)*dA)**2)*dA)
    ax.plot(Aax, p, c=c_, ls=ls, lw=2.5 if ls == '-' else 2, label=lab + r', width $%.4f$' % sd)
ax.axvline(0, c='grey', lw=0.6)
ax.set_xlabel(r'$A$')
ax.set_ylabel(r'$p(A\mid l, w, \sigma_{\rm s})$')
ax.legend(loc='upper left', fontsize=12)
ax.set_title(r'(d) three ways to get rid of $(m,b)$', fontsize=19)
fig.tight_layout()
fig.savefig(os.path.join(figdir, 'fig1_closed_form.pdf'))
plt.close(fig)


# ============================================ fig 2: marginalising over (w, sig): A, m and b
rng = np.random.default_rng(7)
N2, l2, w2, A2, m2, b2, sig2 = 220, 0.0, 1.5, 0.08, 0.010, 0.20, 0.15
w_grid = np.geomspace(0.2, 5.0, 40)
sig_grid = np.linspace(0.6, 1.6, 9)*sig2
W2 = 2.5*w_grid.max()
x2 = rng.uniform(l2 - W2, l2 + W2, N2)
err2 = np.zeros(N2)
y2 = generic_signal(x2, A2, w2, l2, m2, b2) + rng.normal(0, sig2, N2)
f2 = grid_fit(x2, y2, err2, l2, w_grid, sig_grid, W2)
lnW2 = log_weights(f2, w_grid)
Wj = np.exp(lnW2)
pw = Wj.sum(1)
z2 = z_from_mixture(lnW2, f2['A'], f2['sig_A'])
for k in ('A', 'm', 'b'):
    mu = np.sum(Wj*f2[k])
    within = np.sum(Wj*f2['sig_'+k]**2)
    between = np.sum(Wj*(f2[k] - mu)**2)
    print("fig2: %s mean %.4f, within %.4f, between %.4f" % (k, mu, np.sqrt(within), np.sqrt(between)))
print("fig2: z = %.2f, N in window = %d" % (z2, f2['n']))

fig, axs = plt.subplots(1, 4, figsize=[26, 5.8])
cmap = plt.cm.viridis
cnorm = LogNorm(w_grid.min(), w_grid.max())
isb = np.argmax(np.exp(lnW2).sum(0))          # best-supported sig, for panel (a)
ax = axs[0]
for iw, w_ in enumerate(w_grid):
    ax.errorbar(w_, f2['A'][iw, isb], f2['sig_A'][iw, isb], fmt='o', ms=4,
                c=cmap(cnorm(w_)), lw=1)
ax.set_xscale('log')
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel(r'$w$ [deg]')
ax.set_ylabel(r'$\hat A_j \pm \sigma_{A,j}$')
ax.axhline(A2, c='grey', ls='--', lw=1)
ax2 = ax.twinx()
dlnw = np.gradient(np.log(w_grid))
ax2.bar(w_grid, pw/dlnw, width=w_grid*dlnw*0.9, color='grey', alpha=0.35)
ax2.set_ylabel(r'$p(w\mid l)$ per unit $\ln w$', color='grey')
ax.set_title(r'(a) $\hat A_j$ and $p(w\mid l)$', fontsize=19)

for ax, k, true, lab in ((axs[1], 'A', A2, r'$A$'), (axs[2], 'm', m2, r'$m$ [per deg]'),
                         (axs[3], 'b', b2, r'$b$')):
    mu, sd = np.sum(Wj*f2[k]), np.sqrt(np.sum(Wj*(f2['sig_'+k]**2 + (f2[k] - np.sum(Wj*f2[k]))**2)))
    vals = np.linspace(mu - 5*sd, mu + 5*sd, 600)
    for iw in range(0, len(w_grid), 3):
        comp = mix_pdf(vals, lnW2[iw], f2[k][iw], f2['sig_'+k][iw])
        ax.plot(vals, 6*comp, c=cmap(cnorm(w_grid[iw])), lw=1)
    ax.plot(vals, mix_pdf(vals, lnW2, f2[k], f2['sig_'+k]), c='k', lw=2.5,
            label=r'$p(%s\mid l)$' % k)
    ax.axvline(true, c='grey', ls='--', lw=1, label='true')
    if k == 'A':
        ax.axvline(0, c=C_TAIL, lw=0.8)
    ax.set_xlabel(lab)
    ax.legend(loc='upper right', fontsize=13)
    ax.set_yticks([])
axs[1].set_title(r'(b) $p(A\mid l)$, $z=%.1f$' % z2, fontsize=19)
axs[2].set_title(r'(c) $p(m\mid l)$', fontsize=19)
axs[3].set_title(r'(d) $p(b\mid l)$', fontsize=19)
fig.colorbar(ScalarMappable(cnorm, cmap), ax=axs[3], label=r'component $w$ [deg]', pad=0.02)
fig.tight_layout()
fig.savefig(os.path.join(figdir, 'fig2_marginals.pdf'))
plt.close(fig)


# ========================================================== fig 3: priors on w
rng = np.random.default_rng(3)
N3, w3, A3, sig3 = 220, 1.0, 0.05, 0.15
wmin, wmax, nw = 0.1, 5.0, 40
grids = {'linear': np.linspace(wmin, wmax, nw), 'log': np.geomspace(wmin, wmax, nw)}
sg3 = np.linspace(0.6, 1.6, 9)*sig3
W3 = 2.5*wmax
x3 = rng.uniform(-W3, W3, N3)
y3 = generic_signal(x3, A3, w3, 0.0, 0.0, 0.1) + rng.normal(0, sig3, N3)
combos = [('linear', 'flat', 'k', '-'), ('linear', 'log', C_MODEL, '-'),
          ('log', 'flat', 'darkorange', '--'), ('log', 'log', 'purple', '-')]


def cell_edges(v):
    mid = 0.5*(v[1:] + v[:-1])
    return np.concatenate([[v[0] - (mid[0] - v[0])], mid, [v[-1] + (v[-1] - mid[-1])]])


fig, axs = plt.subplots(1, 3, figsize=[21, 5.8])
for gname, wp, c_, ls in combos:
    wg = grids[gname]
    lab = '%s grid, w_prior=%s' % (gname, wp)
    # implied prior: mass per cell = weight_j, density per unit ln w = weight_j / dln w_j
    wt = np.ones(nw) if wp == 'flat' else 1/wg
    dln = np.diff(np.log(np.clip(cell_edges(wg), 1e-3, None)))
    dens = (wt/wt.sum())/dln
    axs[0].step(wg, dens/np.median(dens), where='mid', c=c_, ls=ls, label=lab)
    f3 = grid_fit(x3, y3, np.zeros(N3), 0.0, wg, sg3, W3)
    lnW = log_weights(f3, wg, w_prior=wp)
    p_w = np.exp(lnW).sum(1)
    axs[1].step(wg, p_w/dln, where='mid', c=c_, ls=ls, label=lab)
    z3 = z_from_mixture(lnW, f3['A'], f3['sig_A'])
    Aax = np.linspace(-0.03, 0.17, 600)
    axs[2].plot(Aax, mix_pdf(Aax, lnW, f3['A'], f3['sig_A']), c=c_, ls=ls, label=r'$z = %.2f$' % z3)
    print("fig3: %-6s grid, w_prior %-4s: z = %.2f, P(w > 3) = %.2f" % (gname, wp, z3, p_w[wg > 3].sum()))
axs[0].set_xscale('log'); axs[1].set_xscale('log')
axs[0].set_yscale('log')
axs[0].set_xlabel(r'$w$ [deg]'); axs[1].set_xlabel(r'$w$ [deg]'); axs[2].set_xlabel(r'$A$')
axs[0].set_ylabel(r'implied prior per unit $\ln w$ (arb.)')
axs[1].set_ylabel(r'$p(w\mid l)$ per unit $\ln w$')
axs[2].set_ylabel(r'$p(A\mid l)$')
for xv in (w3,):
    axs[1].axvline(xv, c='grey', ls=':', lw=1)
axs[2].axvline(A3, c='grey', ls=':', lw=1)
axs[2].axvline(0, c=C_TAIL, lw=0.8)
axs[0].legend(fontsize=12, loc='upper center')
axs[2].legend(fontsize=13, loc='upper right')
axs[0].set_title('(a) the prior each choice implies', fontsize=19)
axs[1].set_title(r'(b) $p(w\mid l)$, weak signal', fontsize=19)
axs[2].set_title(r'(c) $p(A\mid l)$', fontsize=19)
fig.tight_layout()
fig.savefig(os.path.join(figdir, 'fig3_w_prior.pdf'))
plt.close(fig)


# ===================================================== fig 4: the matched-filter S/N
# (a) how much of the template survives the line, vs w / window half-width
fig, axs = plt.subplots(1, 3, figsize=[21, 5.8])
ax = axs[0]
xx = np.linspace(-1, 1, 4001)                      # uniform stars, window half-width 1
ratios = np.geomspace(0.01, 1.0, 200)
keep = []
for r_ in ratios:
    uu = generic_signal(xx, 1.0, r_)
    up = uu - np.polyval(np.polyfit(xx, uu, 1), xx)
    keep.append(np.sqrt(np.sum(up**2)/np.sum(uu**2)))
keep = np.array(keep)
ax.plot(ratios, keep, c='k')
ax.plot(ratios, 1/keep, c=C_TAIL, ls='--', label=r'$\sigma_A$ inflation, $1/\cdot$')
for wr in (2/15, 5/15):
    k_ = np.interp(wr, ratios, keep)
    ax.plot(wr, k_, 'o', c=C_MODEL)
    print("fig4a: w/W = %.3f: S/N kept %.2f, sig_A inflated x%.2f" % (wr, k_, 1/k_))
ax.set_xscale('log')
ax.set_ylim(0, 3)
ax.set_xlabel(r'$w$ / window half-width')
ax.set_ylabel(r'$\sqrt{S^{\rm eff}_{uu}/S_{uu}}$ (S/N kept)')
ax.legend(fontsize=13, loc='upper left')
ax.set_title('(a) what the free line costs', fontsize=19)

# (b) pure noise at one l: one template, the best of a bank, the marginal z
rng = np.random.default_rng(8)
N4, sig4, Wh = 300, 0.15, 12.5
wg4 = np.geomspace(0.2, 5.0, 40)
x4 = rng.uniform(-Wh, Wh, N4)
n_real = 20000
U = generic_signal(x4[None, :], 1.0, wg4[:, None])
Xl = np.column_stack([x4, np.ones(N4)])
P = Xl @ np.linalg.solve(Xl.T @ Xl, Xl.T)          # projection onto the line (equal weights)
Uperp = U - U @ P                                   # (n_w, N)
norm_u = np.sqrt(np.sum(Uperp**2, axis=1))/sig4     # sqrt(Suu_eff)
sigA4 = 1/norm_u
iw_true = np.argmin(np.abs(wg4 - 1.5))


def stats_for(Y):
    """rho at w=1.5, max_w |rho| (signed), and the marginal z, for each row of Y (sig known)."""
    rho = (Y @ Uperp.T)/sig4**2/norm_u[None, :]       # (n_real, n_w): A_hat/sig_A
    rho_fix = rho[:, iw_true]
    ib = np.argmax(np.abs(rho), axis=1)
    rho_best = rho[np.arange(len(Y)), ib]
    # mixture weights: lnL_marg + ln sig_A = const + rho^2/2 + ln sig_A (sig fixed)
    lnW = 0.5*rho**2 + np.log(sigA4)[None, :]
    lnW -= logsumexp(lnW, axis=1, keepdims=True)
    lnPp = logsumexp(lnW + log_ndtr(rho), axis=1)
    lnPm = logsumexp(lnW + log_ndtr(-rho), axis=1)
    zm = np.where(lnPm < lnPp, -ndtri_exp(lnPm), ndtri_exp(lnPp))
    return rho_fix, rho_best, zm


Y0 = rng.normal(0, sig4, (n_real, N4)) + 0.3 + 0.01*x4[None, :]   # a line, no wiggle
r_fix, r_best, zm0 = stats_for(Y0)
ax = axs[1]
bins = np.linspace(0, 5, 41)
for arr, c_, lab in ((r_fix, 'k', r'$|\rho|$, one template ($w=1.5$)'),
                     (r_best, C_TAIL, r'$\max_w|\rho|$ (profile)'),
                     (zm0, C_MODEL, r'$|z|$ (marginal over $w$)')):
    q = np.quantile(np.abs(arr), 0.9987)
    ax.hist(np.abs(arr), bins=bins, density=True, histtype='step', color=c_, lw=2,
            label=lab + r', 99.87%%: %.1f' % q)
    print("fig4b: %-30s std %.2f, 99.87%% quantile of |.|: %.2f" % (lab, np.std(arr), q))
ax.plot(bins, 2*norm.pdf(bins), c='grey', ls=':', lw=1.5, label=r'half-normal')
ax.set_xlabel('statistic, pure noise')
ax.set_ylabel('density')
ax.legend(fontsize=11, loc='upper right')
ax.set_title(r'(b) no signal, one $l$', fontsize=19)

# (c) injections: measured vs the expected S/N, A_true / sig_A(w_true)
ax = axs[2]
A_inj = np.linspace(0, 0.09, 10)
exp_snr = A_inj/sigA4[iw_true]
med = {n: [] for n in ('fix', 'best', 'marg')}
lo, hi = {n: [] for n in med}, {n: [] for n in med}
for A_ in A_inj:
    Y = rng.normal(0, sig4, (1000, N4)) + generic_signal(x4, A_, 1.5)[None, :] + 0.3 + 0.01*x4[None, :]
    for n, arr in zip(med, stats_for(Y)):
        med[n].append(np.median(arr)); lo[n].append(np.quantile(arr, 0.16)); hi[n].append(np.quantile(arr, 0.84))
for n, c_, lab in (('fix', 'k', r'$\rho$, true template'), ('best', C_TAIL, r'$\rho$ at best $w$'),
                   ('marg', C_MODEL, r'marginal $z$')):
    ax.plot(exp_snr, med[n], c=c_, label=lab)
    ax.fill_between(exp_snr, lo[n], hi[n], color=c_, alpha=0.15, lw=0)
ax.plot(exp_snr, exp_snr, c='grey', ls=':', lw=1.5, label='1:1')
ax.set_xlabel(r'expected S/N, $A_{\rm true}/\sigma_A(w_{\rm true})$')
ax.set_ylabel('measured')
ax.legend(fontsize=12, loc='upper left')
ax.set_title('(c) injected wiggles', fontsize=19)
fig.tight_layout()
fig.savefig(os.path.join(figdir, 'fig4_snr.pdf'))
plt.close(fig)
print("wrote", figdir)
