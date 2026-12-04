# %%
import os

import agama
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable

# plt.style.use('vedant') #<-- won't work on cannon. need vedant.mplstyle in scripts
import sys
# machine-specific paths live in scripts/paths.py (picks cannon vs. my machine on its own)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd(), 'scripts'))
from paths import repo_path, MPLSTYLE
plt.style.use(MPLSTYLE)
import functions as f
import tsetse as tse
import inputs
from streamframe import StreamFrame
import filter

# other packages... 
from tqdm import tqdm
from matplotlib.gridspec import GridSpec
from matplotlib.gridspec import GridSpecFromSubplotSpec
import astropy.units as u
import gala.coordinates as gc
import gala.dynamics as gd
import gala.potential as gp
from gala.dynamics import mockstream as ms
from gala.units import galactic
from gala.coordinates import reflex_correct
from astropy.table import Table

from scipy.stats import qmc

import pickle
# %%
orbit='gd1'
#  example of good perturbation that i generate
perturber_dict = {
    "mass":1e6,
    "scaleRadius":1.,
    "truncationRadius":0.1,
    "b":0, #1000000,
    "v": 100,
    "t_impact":0.25 / tse.timeUnitGyr,
    'phi1_today':15,
    # "phi1_today":6,
    'b_trl':np.array([0,1,0]),
    'v_trl':np.array([1/np.sqrt(2),1/np.sqrt(2),0]),
    # 'v_trl':np.array([1,0,0]),
    'ramp_frac':0.1 # idk
}
pert_dict_out = tse.gen_perturbed_stream(orbit,
                                         perturber_dict,
                                         fname=None,
                                         Nstars=10000, #<-- since I'm submitting as an array, idrc about making this a little slow...
                                         save=False, outdir=None,
                                         # outdir=OUTDIR+'%s/'%orbit,
                                         mass_loss=True, tdis_gyr=0.1
                                         )

stars_w, prog_w = pert_dict_out['stars_w'], pert_dict_out['prog_w'] #<-- eventually this will be something that I just get from Lucas. 
pot_total = None
prog_mass = 1.12e4

ssc_table, streamframe, track = inputs.inputs_galactocentric(stars_w, prog_w, 
                                                             potential=pot_total, 
                                                             distance=None, #kpc
                                                             stream_frame=gc.GD1Koposov10,
                                                             subtract_orbit=True,
                                                             Glim=22, m_pop=prog_mass) # TODO: LET THE SSP TOTAL MASS CHANGE!

# %%

# %%
phi1_range=None
grid_dict = filter.make_grid_dict(ssc_table, phi1_range=phi1_range, wprior='log', n_points=100)
filter_window_factor = 3. # filter window half-width = filter_window_factor*max(w grid)
unc=True

# filter grid search
res = filter.gridsearch(grid_dict, ssc_table, uncertainties=unc,
                        filter_window_factor=filter_window_factor,
                        min_stars=15)
# marginalized A values
margs = [filter.marginal_A(res, grid_dict, k, w_prior='flat') for k in tqdm(range(len(filter.GRID_KEYS)))] 
w_meds = [filter.marginal_quantiles(res, grid_dict, k, keep='w', q=[0.5], w_prior='flat')[0][:,0] for k in tqdm(range(len(filter.GRID_KEYS)))]
prof = filter.profile_best(res, grid_dict)


# %%
dim = 3
peaks = filter.rank_smooth_peaks(margs, k=10, tol=0.1) #<-- idk exactly
allpeaks = [peaks[d]['peaks'] for d in range(4)]
ipks = peaks[dim]['peaks']

ghosts = filter.ghost_flags(margs, grid_dict, res, allpeaks,
                            rerun=True, ssc=ssc_table, uncertainties=unc,
                            w_prior='flat'
                            )
ghost_flags = ghosts[dim]['flag']

# %%
z_thresh=0
fig, axs, _ = filter.plot_detections(res, grid_dict, ssc_table, 
                                     uncertainties=unc,
                                        z_thresh=z_thresh, phi1_true=None,
                                        keys=['phi2','pm_phi1','pm_phi2','v_gsr'],#[filter.GRID_KEYS[dim]],#, 'pm_phi1'],
                                        # keep_peaks={'v_gsr':[16]},
                                        margs=margs, 
                                        prof=None, w_meds=None, peaks=allpeaks,
                                        ghosts=ghosts, show_ghosts=True)

z99s,  k99s = np.loadtxt(repo_path+'/data/fp_experiment_noiseless.txt')
for z99, ax in zip(z99s, axs[:,1]):
    ax.axhspan(-z99, z99, color='k', alpha=0.2)

# %%
w_prior = 'flat'
w_ax = np.asarray(grid_dict['w'])
fig, axs = plt.subplots(len(filter.GRID_KEYS), 1, figsize=(7, 2.6*len(filter.GRID_KEYS)),
                        sharex=True, constrained_layout=True)
for k, key in enumerate(filter.GRID_KEYS):
    ax = axs[k]
    _, p_w = filter.marginal_quantiles(res, grid_dict, k, keep='w', q=(0.5,), w_prior=w_prior)
    pk = allpeaks[k]
    colors = plt.cm.viridis(np.linspace(0, 0.9, max(len(pk), 1)))
    for i, (c, il) in enumerate(zip(colors, pk)):
        ratio = margs[k]['var_between'][il] / margs[k]['var_within'][il]
        ax.plot(w_ax, p_w[il], color=c, lw=1.5,
                 ls='--' if ghosts[k]['flag'][i] else '-',
                label=r'$l = %.0f$, $z = %.1f$, btw/wtn $= %.2g$, %s'
                      % (grid_dict['l'][il], margs[k]['z'][il], ratio, ghosts[k]['class'][i]))
    ax.axvline(w_ax[-1], color='gray', ls=':', lw=1)
    ax.set_ylim(bottom=0)
    ax.set_ylabel(r'$p(w \mid l)$, $%s$' % filter.SYMBOLS[key])
    # if len(pk):
    #     ax.legend(fontsize=7, loc='upper left', frameon=False)
    # else:
    #     ax.text(0.5, 0.5, r'no peaks with $|z| \geq %g$' % z_thresh,
    #             transform=ax.transAxes, ha='center', va='center', color='gray')
axs[-1].set_xlabel(r'$w$ [deg]')
# %%
fig, axs = plt.subplots(4,1,figsize=[8,12])

yl = [r'$\phi_2$', r'$\mu_{\phi_1}$', r'$\mu_{\phi_2}$', r'$v_{\rm gsr}$']
for dim in range(4):
    ax = axs[dim]

    fp_thresh = z99s[dim]

    run_thresh = k99s[dim]


    print(fp_thresh)
    ax.axhspan(-fp_thresh, fp_thresh, color='k', alpha=0.1)
    peaks = filter.rank_smooth_peaks(margs, k=run_thresh, tol=0.1) #<-- ??? 
    allpeaks = [peaks[d]['peaks'] for d in range(4)]
    dimpeaks = peaks[dim]

    ghosts = filter.ghost_flags(margs, grid_dict, res, allpeaks,
                                rerun=True, ssc=ssc_table, uncertainties=unc,
                                verbose=False, w_prior='flat')

    ghost_flags = ghosts[dim]['flag']



    ax.plot(grid_dict['l'], margs[dim]['z'], c='k', lw=1)


    ghost_counter, smooth_counter, notsmooth_counter = 0,0,0
    for jj, p in enumerate(dimpeaks['peaks']):

        z = dimpeaks['z'][jj]
        if ghost_flags[jj]:
            # continue
            ax.scatter(grid_dict['l'][p], z, c='coral', label='ghost' if ghost_counter==0 else None)
            ghost_counter+=1
            continue # in this case do not check if smooth, just discard.

        smooth = dimpeaks['smooth'][jj]
        if smooth:
            ax.scatter(grid_dict['l'][p], z, 
                    c='mediumseagreen', label = 'success?' if smooth_counter==0 else None)
            smooth_counter+=1
        if not smooth:
            ax.scatter(grid_dict['l'][p], z, marker='x', c='k', lw=1, s=50, label='not smooth' if notsmooth_counter==0 else None)
            notsmooth_counter+=1

        ax.set_ylabel(r'$A/\sigma$; %s'%yl[dim])
axs[0].legend(loc='upper left', bbox_to_anchor=[1,1])



# %%
### AT THE LEFTMOST PEAK THAT PASSES GHOST AND SMOOTHNESS TESTS, PLOT JOINT POSTERIORS:
corner_key = 'pm_phi1'     # which dimension: 'phi2', 'pm_phi1', 'pm_phi2', 'v_gsr'
corner_w_prior = 'flat'    # w prior for the posterior (margs above were made with 'flat')
ghost_w_prior = 'flat'     # w prior for ghost_flags, as in the cell above
w_lo = 2e0                 # lower limit of the w axis [deg]
n_samples = 200000
rng = np.random.default_rng(0)

kc = filter._res_keys(res).index(corner_key)

# --- quality tests, same settings as the cell above, then the leftmost survivor
pk_c = filter.rank_smooth_peaks(margs, k=k99s[kc], tol=0.1)
allpeaks_c = [pk_c[d]['peaks'] for d in range(len(pk_c))]
ghosts_c = filter.ghost_flags(margs, grid_dict, res, allpeaks_c,
                              rerun=True, ssc=ssc_table, uncertainties=unc,
                              verbose=False, w_prior=ghost_w_prior)
ok = pk_c[kc]['smooth'] & ~ghosts_c[kc]['flag']
if not ok.any():
    raise RuntimeError('no peak in %s passes the smoothness and ghost tests' % corner_key)
cand = pk_c[kc]['peaks'][ok]
il_c = cand[np.argmin(grid_dict['l'][cand])]
l_c = grid_dict['l'][il_c]
print('%s: leftmost good peak at l = %.2f deg (z = %+.2f), of %i good peaks'
      % (corner_key, l_c, margs[kc]['z'][il_c], ok.sum()))

# --- full (A, m, b) covariance at each (w, sig): rebuild the 3x3 normal matrix
# F = [u, xc, 1]^T diag(1/s2) [u, xc, 1] on the same stars gridsearch used
w_ax = np.asarray(grid_dict['w'], dtype=float)
sig_ax = filter._sig_grid(grid_dict, corner_key).astype(float)
n_w, n_s = len(w_ax), len(sig_ax)
xw, yw, ew = filter._window_data(ssc_table, corner_key, l_c, res['window_width'],
                                 uncertainties=unc)
xc = xw - l_c
ivar = 1.0 / (sig_ax[:, None]**2 + ew[None, :]**2)              # (n_s, n_star)
u = filter.generic_signal(xc[None, :], 1.0, w_ax[:, None])       # (n_w, n_star)
Suu, Sux, Su1 = u**2 @ ivar.T, u @ (ivar*xc).T, u @ ivar.T       # (n_w, n_s)
Sxx, Sx1, S11 = ivar @ xc**2, ivar @ xc, ivar.sum(axis=1)        # (n_s,)
F = np.empty((n_w, n_s, 3, 3))
F[..., 0, 0], F[..., 0, 1], F[..., 0, 2] = Suu, Sux, Su1
F[..., 1, 0], F[..., 2, 0] = Sux, Su1
F[..., 1, 1], F[..., 1, 2] = Sxx[None, :], Sx1[None, :]
F[..., 2, 1], F[..., 2, 2] = Sx1[None, :], S11[None, :]

mu = np.stack([res[n][il_c, :, :n_s, kc] for n in ('A_hat', 'm_hat', 'b_hat')], axis=-1)  # (n_w, n_s, 3)
W = np.exp(filter.mixture_weights(res, grid_dict, kc, w_prior=corner_w_prior)[il_c, :, :n_s])
good = np.isfinite(W) & np.all(np.isfinite(mu), axis=-1) & (W > 0)
cov = np.full_like(F, np.nan)
cov[good] = np.linalg.inv(F[good])
# sanity check against gridsearch: sqrt(cov_AA) should be res['sig_A']
sigA_res = res['sig_A'][il_c, :, :n_s, kc]
print('max |sqrt(cov_AA)/sig_A - 1| = %.2e'
      % np.nanmax(np.abs(np.sqrt(cov[good][:, 0, 0]) / sigA_res[good] - 1)))

# --- sample the mixture: pick (w, sig) by weight, then (A, m, b) from its gaussian.
# sig is summed over (marginalised) by just dropping it.
p_comp = np.where(good, W, 0.0).ravel()
p_comp /= p_comp.sum()
j = rng.choice(len(p_comp), size=n_samples, p=p_comp)
iw_s, is_s = np.unravel_index(j, (n_w, n_s))
chol = np.zeros_like(F)
chol[good] = np.linalg.cholesky(cov[good])
draws = mu[iw_s, is_s] + np.einsum('nij,nj->ni', chol[iw_s, is_s], rng.standard_normal((n_samples, 3)))
samples = {'A': draws[:, 0], 'w': w_ax[iw_s], 'm': draws[:, 1], 'b': draws[:, 2]}

# --- corner plot. w is discrete, so its bins are the grid cells (geometric midpoints)
sym = filter.SYMBOLS[corner_key]
unit = filter.YLABELS[corner_key].split('[')[-1].rstrip(']')
labels = {'A': r'$A_{%s}$ [%s]' % (sym, unit), 'w': r'$w$ [deg]',
          'm': r'$m_{%s}$ [%s/deg]' % (sym, unit), 'b': r'$b_{%s}$ [%s]' % (sym, unit)}
names = ['A', 'w', 'm', 'b']
w_sorted = np.sort(w_ax)
w_mid = np.sqrt(w_sorted[1:] * w_sorted[:-1])
w_edges = np.concatenate([[w_sorted[0]**2 / w_mid[0]], w_mid, [w_sorted[-1]**2 / w_mid[-1]]])

def _edges(name, nb=50):
    if name == 'w':
        return w_edges
    lo, hi = np.percentile(samples[name], [0.1, 99.9])
    return np.linspace(lo, hi, nb + 1)
edges = {n: _edges(n) for n in names}

# 50th percentile of each 1-d marginal. A, m, b from the samples; w from
# marginal_quantiles (cdf interpolated between grid values, so it isn't snapped
# to a grid point the way a sample median of a discrete w would be)
med = {n: np.median(samples[n]) for n in ('A', 'm', 'b')}
med['w'] = filter.marginal_quantiles(res, grid_dict, kc, keep='w', q=(0.5,),
                                     w_prior=corner_w_prior)[0][il_c, 0]

nd = len(names)
fig, axs = plt.subplots(nd, nd, figsize=(2.4*nd, 2.4*nd))
for r in range(nd):
    for c in range(nd):
        ax = axs[r, c]
        nx, ny = names[c], names[r]
        if c > r:
            ax.axis('off')
            continue
        if r == c:
            ax.hist(samples[nx], bins=edges[nx], density=True, histtype='step', color='k')
            ax.axvline(med[nx], color='tomato', lw=1)
            ax.set_yticks([])
        else:
            H, xe, ye = np.histogram2d(samples[nx], samples[ny], bins=[edges[nx], edges[ny]])
            ax.pcolormesh(xe, ye, H.T, cmap='Greys', rasterized=True)
            ax.axvline(med[nx], color='tomato', lw=0.8)
            ax.axhline(med[ny], color='tomato', lw=0.8)
            ax.plot(med[nx], med[ny], 's', color='tomato', ms=3)
            if ny == 'w':
                ax.set_yscale('log')
                ax.set_ylim(w_lo, w_edges[-1])
        if nx == 'w':
            ax.set_xscale('log')
            ax.set_xlim(w_lo, w_edges[-1])
        # which='both': log (w) axes put labels on minor ticks too, which
        # set_xticklabels([]) and a plain tick_params(labelsize=...) miss
        if r == nd - 1:
            ax.set_xlabel(labels[nx], fontsize=10)
        else:
            ax.tick_params(axis='x', which='both', labelbottom=False)
        if c == 0 and r > 0:
            ax.set_ylabel(labels[ny], fontsize=10)
        elif c != r:
            ax.tick_params(axis='y', which='both', labelleft=False)
        ax.tick_params(which='both', labelsize=7)
fig.suptitle(r'$%s$: joint posterior at $l = %.2f^\circ$ ($z = %+.1f$), $\sigma_{\rm stream}$ marginalised'
             % (sym, l_c, margs[kc]['z'][il_c]) + '\nred: marginal medians',
             fontsize=10)
fig.subplots_adjust(hspace=0.08, wspace=0.08)
# %%
