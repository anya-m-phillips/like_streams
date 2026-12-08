# %%
import agama
import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import cmasher as cmr
import multiprocessing as mp

from scipy.stats import binned_statistic
from scipy.signal import argrelextrema, find_peaks
from scipy.special import logsumexp, ndtr, ndtri_exp, log_ndtr
from scipy.optimize import brentq
from scipy.interpolate import UnivariateSpline, CubicSpline
# from scipy.interpolate import CubicSpline

from astroquery.gaia import Gaia
from astropy.coordinates import SkyCoord, Galactocentric
import h5py
# plt.style.use('vedant') #<-- won't work on cannon. need vedant.mplstyle in scripts
import sys
# machine-specific paths live in scripts/paths.py (picks cannon vs. my machine on its own)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd(), 'scripts'))
from paths import repo_path, MPLSTYLE
plt.style.use(MPLSTYLE)
import functions as f
import tsetse as tse
from streamframe import StreamFrame

import inputs
import filter 

from tqdm import tqdm
from matplotlib.gridspec import GridSpec
from matplotlib.gridspec import GridSpecFromSubplotSpec
import astropy.units as u
import astropy.constants as const
import gala.coordinates as gc
import gala.dynamics as gd
import gala.potential as gp
from gala.dynamics import mockstream as ms
from gala.units import galactic
from gala.coordinates import reflex_correct
from astropy.table import Table
import pickle

from pygaia.errors.astrometric import parallax_uncertainty, proper_motion_uncertainty, total_proper_motion_uncertainty, total_position_uncertainty
import viamock  # viamock + extra site-packages are put on sys.path by paths.py
import artpop
# %%
# load gaia data -- we will directly sample errors from here

file = repo_path+'/data/streammem_members_v2.0.1.h5'
with h5py.File(file, 'r') as f:
    members = Table(f['members'][:])   # 35,539 rows
    null    = Table(f['null'][:])      # 136 rows
    streams = Table(f['streams'][:])   # 17 rows
    attrs   = dict(f.attrs)            # catalog metadata (clean_rule, threshold_rule, version, ...)


s = members[members['stream']=='GD-1']
print(len(s))
clean = (
    (s["p_mem"] > 0.9)                       # or a threshold read off /null for your purity target
    & ~s["in_progenitor"]                    # drop the bound cluster (Pal 5, NGC 6397, ...)
    & (s["dup_flag"] == 0) & ~s["uninf_astrom"] # duplicates; pm error > 1 mas/yr
    & ~(s["ruwe"] > 1.4)                     # keeps NaN RUWE (SEAPipe/NSS astrometry)
    & (s['p_thin']>0.5) # remove cocoon; optional.
)

t = s[clean]
print(len(t))

t['ra_error'] = np.zeros(len(t)) * u.degree
t['dec_error'] = np.zeros(len(t)) * u.degree
t['ra_dec_corr'] = np.zeros(len(t))


p = repo_path+'/data/jarvis26_table3.fits'
stream_tracks = Table.read(p, format='fits')
phi1_nodes = np.array(stream_tracks['phi1']) # degree
phi2_nodes = np.array(stream_tracks['phi2'])
pmphi1_nodes = np.array(stream_tracks['mu_phi1']) # mas/yr
pmphi2_nodes = np.array(stream_tracks['mu_phi2']) # mas/yr

# initialize splines that return proper motions in mas/yr: 
phi2_spline   = CubicSpline(phi1_nodes, phi2_nodes)
pmPhi1_spline = CubicSpline(phi1_nodes, pmphi1_nodes)
pmPhi2_spline = CubicSpline(phi1_nodes, pmphi2_nodes)


# distance track: jarvis+26, table 1
phi1_jarvis = np.array([-90, -70, -50, -35, -20, 0, 25, 40]) * u.degree
d_jarvis = np.array([9.12, 8.32, 7.76, 7.59, 8.32, 9.77, 14.45, 19.95]) * u.kpc
distance_spline = CubicSpline(phi1_jarvis.to(u.degree).value, d_jarvis.to(u.kpc).value)

D_GD1 = 8.5 * u.kpc
galcen_frame = Galactocentric()  # astropy defaults, same as inputs.py

c_obs = SkyCoord(ra=t['ra']*u.degree, 
                 dec=t['dec']*u.degree, 
                #  distance=np.full(len(t), D_GD1.value) * D_GD1.unit,
                 pm_ra_cosdec=t['pmra']*u.mas/u.yr, 
                 pm_dec=t['pmdec']*u.mas/u.yr,
                 radial_velocity=np.zeros(len(t)) * u.km/u.s, frame='icrs')
sc_obs = c_obs.transform_to(gc.GD1Koposov10)                                  # observed (heliocentric) pms

#. now that i have phi1, map onto the distance track from jarvis+26
c_obs = SkyCoord(ra=t['ra']*u.degree, 
                 dec=t['dec']*u.degree, 
                 distance=distance_spline(sc_obs.phi1.to(u.degree).value) * u.kpc,
                 pm_ra_cosdec=t['pmra']*u.mas/u.yr, 
                 pm_dec=t['pmdec']*u.mas/u.yr,
                 radial_velocity=np.zeros(len(t)) * u.km/u.s, frame='icrs')
sc = gc.reflex_correct(c_obs, galactocentric_frame=galcen_frame).transform_to(gc.GD1Koposov10)  # reflex corrected
# sc=sc_obs
#### propagate Gaia (ICRS) uncertainties into GD-1 stream coordinates.
# ICRS -> GD1Koposov10 is a pure rotation of the sphere, so at each star the tangent-plane offsets
# (ra*, dec) and the proper motions (pmra*, pmdec) both rotate by the same local 2x2 matrix R:
#     cov_gd1 = R @ cov_icrs @ R.T
# note gaia's ra_error and pmra_error are already the "starred" quantities (i.e. include cos(dec)).
# the reflex correction just subtracts a fixed (per-star) vector at fixed distance, so it doesn't change
# these errors (the 8.5 kpc distance is treated as exact; no distance uncertainty is propagated).

def local_rotation_to_gd1(coord):
    """per-star 2x2 matrix taking (pm_ra_cosdec, pm_dec) -> (pm_phi1_cosphi2, pm_phi2).
    built by transforming unit proper motions along each ICRS axis, so it's exact for this frame."""
    n = len(coord)
    R = np.empty((n, 2, 2))
    for j, (e_ra, e_dec) in enumerate([(1., 0.), (0., 1.)]):
        unit_pm = SkyCoord(ra=coord.ra, dec=coord.dec,
                           pm_ra_cosdec=np.full(n, e_ra)*u.mas/u.yr,
                           pm_dec=np.full(n, e_dec)*u.mas/u.yr, frame='icrs')
        g = unit_pm.transform_to(gc.GD1Koposov10)
        R[:, 0, j] = g.pm_phi1_cosphi2.to_value(u.mas/u.yr)
        R[:, 1, j] = g.pm_phi2.to_value(u.mas/u.yr)
    return R

def cov_2x2(sig1, sig2, rho):
    C = np.empty((len(sig1), 2, 2))
    C[:, 0, 0] = sig1**2
    C[:, 1, 1] = sig2**2
    C[:, 0, 1] = C[:, 1, 0] = rho * sig1 * sig2
    return C

R = local_rotation_to_gd1(c_obs)
assert np.allclose(R @ R.transpose(0, 2, 1), np.eye(2), atol=1e-8)  # should be a pure rotation

cov_pos_icrs = cov_2x2(t['ra_error'], t['dec_error'],
                       np.asarray(t['ra_dec_corr']))
cov_pm_icrs  = cov_2x2(t['pmra_error'], t['pmdec_error'],
                       np.asarray(t['pmra_pmdec_corr']))

cov_pos_gd1 = R @ cov_pos_icrs @ R.transpose(0, 2, 1)   # mas^2, in (phi1*cos(phi2), phi2)
cov_pm_gd1  = R @ cov_pm_icrs  @ R.transpose(0, 2, 1)   # (mas/yr)^2, in (pm_phi1_cosphi2, pm_phi2)

# stream coordinates + errors into the table
t['phi1'] = sc.phi1.wrap_at(180*u.deg).to(u.deg)
t['phi2'] = sc.phi2.to(u.deg)
t['pm_phi1_cosphi2'] = sc.pm_phi1_cosphi2.to(u.mas/u.yr)   # reflex corrected
t['pm_phi2'] = sc.pm_phi2.to(u.mas/u.yr)                     # reflex corrected
t['pm_phi1_cosphi2_obs'] = sc_obs.pm_phi1_cosphi2.to(u.mas/u.yr)  # observed, not reflex corrected
t['pm_phi2_obs'] = sc_obs.pm_phi2.to(u.mas/u.yr)

# phi1 error: divide out cos(phi2) so it's the error on phi1 itself (tiny effect for GD-1, phi2 ~ 0)
t['phi1_error'] = np.sqrt(cov_pos_gd1[:, 0, 0]) / np.cos(sc.phi2) * u.mas
t['phi2_error'] = np.sqrt(cov_pos_gd1[:, 1, 1]) * u.mas
t['phi1_phi2_corr'] = cov_pos_gd1[:, 0, 1] / np.sqrt(cov_pos_gd1[:, 0, 0] * cov_pos_gd1[:, 1, 1])

t['pm_phi1_cosphi2_error'] = np.sqrt(cov_pm_gd1[:, 0, 0]) * u.mas/u.yr
t['pm_phi2_error'] = np.sqrt(cov_pm_gd1[:, 1, 1]) * u.mas/u.yr
t['pm_phi1_pm_phi2_corr'] = cov_pm_gd1[:, 0, 1] / np.sqrt(cov_pm_gd1[:, 0, 0] * cov_pm_gd1[:, 1, 1])

### GET EVERYTHING TOGETHER THAT WE WOULD NEED FOR THE FILTER.
# plain floats in the units the filter works in: deg for phi1/phi2, mas/yr for the pms,
# kpc for distance. the *_err columns MUST be in the same units as the data: the gaia
# position errors are in mas, so they're converted to deg here (otherwise they're
# compared to the deg precision limits and added in quadrature with deg widths).
ssc_table = Table()
ssc_table['phi1'] = t['phi1'].quantity.to_value(u.deg)
ssc_table['phi1_noised'] = t['phi1'].quantity.to_value(u.deg)
ssc_table['phi2_noised'] = t['phi2'].quantity.to_value(u.deg) - phi2_spline(ssc_table['phi1'])
ssc_table['pm_phi1_noised'] = t['pm_phi1_cosphi2'].quantity.to_value(u.mas/u.yr) - pmPhi1_spline(ssc_table['phi1'])
ssc_table['pm_phi2_noised'] = t['pm_phi2'].quantity.to_value(u.mas/u.yr) - pmPhi2_spline(ssc_table['phi1'])
ssc_table['distance'] = np.full(len(t), D_GD1.to_value(u.kpc))
# no radial velocities: v_gsr is left out entirely, and the filter is told to skip it
# with keys=GRID_KEYS below.

ssc_table['phi1_err'] = t['phi1_error'].quantity.to_value(u.deg)
ssc_table['phi2_err'] = t['phi2_error'].quantity.to_value(u.deg)
ssc_table['pm_phi1_err'] = t['pm_phi1_cosphi2_error'].quantity.to_value(u.mas/u.yr)
ssc_table['pm_phi2_err'] = t['pm_phi2_error'].quantity.to_value(u.mas/u.yr)

# plot_detections' left column shows the "noiseless" columns. real data has no
# noiseless version, so it just shows the observed values for every star (no precision cut).
for key in ['phi2', 'pm_phi1', 'pm_phi2']:
    ssc_table[key] = ssc_table[key+'_noised']



# %%
precision_limits = {'phi2': 500 * u.microarcsecond.to(u.deg),  # deg
                    'pm_phi1': 0.2,                             # mas/yr
                    'pm_phi2': 0.2}  
def binned_wmean(phi1, x, xerr, edges):
    """Inverse-variance weighted mean of x in phi1 bins, with its uncertainty.
    The error is the weighted standard deviation / sqrt(N_eff), so it includes the
    intrinsic scatter as well as the measurement errors (1/sqrt(sum w) alone would leave
    the intrinsic scatter out)."""
    phi1, x, xerr = np.asarray(phi1), np.asarray(x), np.asarray(xerr)
    w = 1 / xerr**2
    sum_w   = binned_statistic(phi1, w,      statistic='sum', bins=edges).statistic
    sum_wx  = binned_statistic(phi1, w*x,    statistic='sum', bins=edges).statistic
    sum_wxx = binned_statistic(phi1, w*x**2, statistic='sum', bins=edges).statistic
    sum_ww  = binned_statistic(phi1, w**2,   statistic='sum', bins=edges).statistic
    count   = binned_statistic(phi1, x,      statistic='count', bins=edges).statistic
    center  = binned_statistic(phi1, phi1,   statistic='median', bins=edges).statistic

    mean = sum_wx / sum_w
    wvar = sum_wxx / sum_w - mean**2          # weighted variance within the bin
    n_eff = sum_w**2 / sum_ww                 # effective number of stars
    err = np.sqrt(np.clip(wvar, 0, None) / n_eff)
    return center, mean, err, count

# %%
rng = np.random.default_rng(np.random.randint(10000))

all_results = []
all_gds = []
all_margs = []
all_wmeds = []
all_profs = []

ndraws = 10
GRID_KEYS = ['phi2','pm_phi1','pm_phi2']
n_null = len(ssc_table)  # same number of stars as the real GD-1 sample
# phi1_lo, phi1_hi = -50, 50
for j in range(1):
    # null stream: uniform in phi1, gaussian residuals with the default intrinsic widths
    ssc_table_null = Table()
    ssc_table_null['phi1'] = ssc_table['phi1'] # rng.uniform(phi1_lo, phi1_hi, size=n_null) 
    ssc_table_null['distance'] = np.full(n_null, D_GD1.to_value(u.kpc))
    for key in GRID_KEYS:
        ssc_table_null[key] = rng.normal(0, filter.streamwidths_test[key], size=n_null)



    # errors bootstrapped (with replacement) from the real GD-1 stars, then noise as in inputs.get_noise
    # (position errors are currently all zero in ssc_table, so phi1/phi2 come out un-noised)
    idx = rng.choice(len(ssc_table), size=n_null, replace=False)
    for key in ['phi1'] + GRID_KEYS:
        ssc_table_null[key+'_err'] = np.asarray(ssc_table[key+'_err'])[idx]
        ssc_table_null[key+'_noise'] = rng.normal(0, ssc_table_null[key+'_err'])
        ssc_table_null[key+'_noised'] = ssc_table_null[key] + ssc_table_null[key+'_noise']


    # ---- bin null and real stars along phi1 in the same equal-count bins ----
    # edges are quantiles of the real phi1, so each bin holds ~len(ssc_table)/n_bins stars
    # (the null reuses the real phi1 values, so its bins have the same counts).
    n_bins = 30
    pm_key = 'pm_phi1'
    # phi1_edges = np.quantile(np.asarray(ssc_table['phi1']), np.linspace(0, 1, n_bins+1))
    phi1_edges = np.arange(-85, 15, 2)

    null_c, null_mean, null_err, null_n = binned_wmean(ssc_table_null['phi1'],
                                                       ssc_table_null[pm_key+'_noised'],
                                                       ssc_table_null[pm_key+'_err'], phi1_edges)
    real_c, real_mean, real_err, real_n = binned_wmean(ssc_table['phi1'],
                                                       ssc_table[pm_key+'_noised'],
                                                       ssc_table[pm_key+'_err'], phi1_edges)
    print("stars per bin (real):", real_n.astype(int))

    fig, axs = plt.subplots(2,1,figsize=[8,6],sharex=True, sharey=True)
    plt.subplots_adjust(hspace=0, wspace=0)
    axs[0].errorbar(null_c, null_mean, yerr=null_err, fmt='o', c='k', ms=3, capsize=2)
    axs[1].errorbar(real_c, real_mean, yerr=real_err, fmt='o', c='k', ms=3, capsize=2)
    for ax, lab in zip(axs, ['null', 'GD-1']):
        ax.axhline(0, c='gray', lw=0.5, ls='--')
        ax.text(0.02, 0.85, lab, transform=ax.transAxes)
        ax.set_ylabel(r'$\Delta\mu_{\phi_1}$ [mas/yr]' if pm_key == 'pm_phi1' else r'$\Delta\mu_{\phi_2}$ [mas/yr]')
    axs[1].set_xlabel(r'$\phi_1$ [deg]')



# %%
    phi1_range = None #(-80, -60)


    grid_dict = filter.make_grid_dict(ssc_table_null, 
                                    #   phi1_range=(-100,10), 
                                    grid_keys=GRID_KEYS,
                                    wprior='log', #<-- sample this in log space, mathematically treat as flat in future computing of the posterior. 
                                    phys_width_max=2.5,
                                    phys_width_min=25*u.pc.to(u.kpc), 
                                    n_points=200)
    all_gds.append(grid_dict)



    for key, lim in precision_limits.items():
        n_pass = np.sum(filter.obs_limit(ssc_table_null, key, precision_limit=lim))
        print("%-8s err <= %.3g: %i of %i stars pass (%.0f%%)" % (key, lim, n_pass, len(ssc_table_null), 100*n_pass/len(ssc_table_null)))


    unc=True
    print("draw %i:"%j)
    res = filter.gridsearch(grid_dict, ssc_table_null, uncertainties=unc,
                            precision_limits=precision_limits,
                            filter_window_factor=3,
                            min_stars=15,
                            keys=GRID_KEYS)
    all_results.append(res)
    margs = [filter.marginal_A(res, grid_dict, k, w_prior='flat') for k in tqdm(range(len(GRID_KEYS)))]
    w_meds = [filter.marginal_quantiles(res, grid_dict, k, keep='w', q=[0.5], w_prior='flat')[0][:,0] for k in tqdm(range(len(GRID_KEYS)))]
    prof = filter.profile_best(res, grid_dict)

    all_margs.append(margs)
    all_wmeds.append(w_meds)
    all_profs.append(prof)
# %%
fig, ax = plt.subplots()
ax.plot(grid_dict['l'], prof['A'][:,0]/prof['sig_A'][:,0])
# %%
outdir = repo_path+"/data/null/"
orbit='noise'
fp_dict = {
    # "results":all_results, #<-- makes the file WAY WAY WAY too big. 
    "grids":all_gds,
    "margs":all_margs,
    "wmeds":all_wmeds,
    "profs":all_profs
}
with open(outdir+orbit+"_fps", 'wb') as handle:
    pickle.dump(fp_dict, handle, protocol=pickle.HIGHEST_PROTOCOL)

# %%
with open(outdir+orbit+"_fps", 'rb') as handle:
    fp_dict = pickle.load(handle)

all_gds, all_margs, all_wmeds, all_profs = [fp_dict[k] for k in list(fp_dict.keys())]

# %%
len(all_margs)
# %%
fig, axs = plt.subplots(3, 1,figsize=[4, 16], sharex=True)
plt.subplots_adjust(wspace=0, hspace=0)

zs_per_dim = [[],[],[]]
wmeds_per_dim = [[],[],[]]


runs_per_dim = [[],[],[]]

for j in range(len(all_margs)):
    margs_here = all_margs[j]
    grid_dict_here = all_gds[j]
    pkdct = filter.rank_smooth_peaks(margs_here, k=10, tol=0.05)

    for kk in range(3):
        dim=kk
        ipks = pkdct[dim]['peaks']
        ls = grid_dict_here['l'][ipks] #<-- locations of peaks

        zs_per_dim[dim]+=list(margs_here[dim]['z'])
        wmeds_per_dim[dim]+=list(all_wmeds[j][dim])

        ### ALSO WANT THE DISTRIBUTION OF PEAK 'k' values. 
        nleft, nright = pkdct[dim]['n_left'], pkdct[dim]['n_right']
        runs_per_dim[dim]+=list(nleft)
        runs_per_dim[dim]+=list(nright)

        axs[kk].plot(grid_dict_here['l'], 
                     margs_here[dim]['z'], 
                     lw=.5, c='k')
        
# %%
# ##### plot of amplitude z-score as a function of what the marginalized width is?

# fig, axs = plt.subplots(3, 1, figsize=[4, 12], sharex=True)
# plt.subplots_adjust(wspace=0, hspace=0)
# for kk in range(3):
#     axs[kk].scatter(wmeds_per_dim[kk], np.abs(zs_per_dim[kk]), s=1, c='k', alpha=.3)
#     axs[kk].set_ylabel(r'SNR, dim %i' % kk)
#     axs[kk].set_xscale('log')
# axs[-1].set_xlabel('marginalized w (median)')
# # for ax in axs:
# #     ax.set_xscale('log')
# %%
# fig, ax = plt.subplots(figsize=[8,3])
# ax.scatter(ssc_table_null['phi1'], ssc_table_null['pm_phi1'], s=1, c='k')
# %%
# fig, ax = plt.subplots()
zthresh99s = []
colors = ['red',
          'orange',
          'yellowgreen']

for k, zs in enumerate(zs_per_dim):
    z99 = np.quantile(np.abs(zs), 0.99)

    zthresh99s.append(z99)
    # ax.hist(np.abs(zs), bins=50, histtype='step', color=colors[k])
    # ax.axvline(z99, color=colors[k])
run99s = []
# fig, ax = plt.subplots()
for k, runs in enumerate(runs_per_dim):
    run99 = np.quantile(runs, 0.99)
    run99s.append(run99)
    # ax.hist(np.abs(runs), bins=50, histtype='step', color=colors[k])
    # ax.axvline(run99, color=colors[k], lw=1)
# %%
np.savetxt(repo_path+"/data/null/noise_thresh.txt", np.array([zthresh99s, run99s]), fmt='%.18e', delimiter=' ', newline='\n', header='', footer='', comments='# ', encoding=None)
# %%
z99s, k99s = np.loadtxt(repo_path+"/data/null/noise_thresh.txt")

# %%
#------------------------------------------#
# NOW RUN ON DR4 GD1
#------------------------------------------#
wprior = 'flat'
GRID_KEYS = ['phi2','pm_phi1','pm_phi2'] # the dimensions to search. no v_gsr in this data.
grid_dict = filter.make_grid_dict(ssc_table_null, #phi1_range=[-100,30], 
                                  phi1_range=None, #[5,10],
                                  grid_keys=GRID_KEYS,
                                  wprior='log', #<-- sample this in log space, mathematically treat as flat in future computing of the posterior. 
                                  phys_width_max=2.5,
                                  phys_width_min=25*u.pc.to(u.kpc), 
                                  n_points=200)

filter_window_factor = 300000. # filter window half-width = filter_window_factor*max(w grid)
unc=True
# filter grid search
res = filter.gridsearch(grid_dict, ssc_table, uncertainties=unc,
                        filter_window_factor=filter_window_factor,
                        precision_limits=precision_limits,
                        min_stars=15, keys=GRID_KEYS)
margs = [filter.marginal_A(res, grid_dict, k, w_prior=wprior) for k in tqdm(range(len(GRID_KEYS)))] 
w_meds = [filter.marginal_quantiles(res, grid_dict, k, keep='w', q=[0.5], w_prior=wprior)[0][:,0] for k in tqdm(range(len(GRID_KEYS)))]
prof = filter.profile_best(res, grid_dict)
 
# %%
peaks = filter.rank_smooth_peaks(margs, k=5, tol=0.1) #<-- idk exactly
allpeaks = [peaks[d]['peaks'] for d in range(len(GRID_KEYS))]
ghosts = filter.ghost_flags(margs, grid_dict, res, allpeaks,
                            rerun=True, ssc=ssc_table, uncertainties=unc,
                            w_prior=wprior
                            )

# %%
labels=[r'$\phi_2~[\degree]$', 
        r'$\mu_{\phi_1}~[\rm mas~yr^{-1}]$', 
        r'$\mu_{\phi_2}~[\rm mas~yr^{-1}]$', 
        r'$v_{\rm GSR}$ [km/s]']
for dim in range(3):
    print(dim)
    ipks = peaks[dim]['peaks']
    smooth = peaks[dim]['smooth']
    ghost_flags = ghosts[dim]['flag']

    fig, [ax,ax2] = plt.subplots(2,1,figsize=[8,6], sharex=True)
    plt.subplots_adjust(wspace=0.03, hspace=0.03)
    ax.scatter(ssc_table_null['phi1'], ssc_table_null[GRID_KEYS[dim]+"_noised"], c='k', s=1)

    zs = np.abs(margs[dim]['z'][ipks])
    
    ax2.plot(grid_dict['l'],margs[dim]['z'], c='k', lw=1)

    false_alarm = (zs<z99s[dim]) | ghost_flags #z99s[dim]) | ghost_flags#(~smooth) #| ghost_flags |  #<-- or smth
    ax2.axhspan(-z99s[dim], z99s[dim], color='k', alpha=0.1)
    for kk, ipk in enumerate(ipks):
        # if kk>0:
        #     continue
        if false_alarm[kk]:
            continue

        l_pk = grid_dict['l'][ipk]
        w_pk = w_meds[dim][ipk]
        A_pk = margs[dim]['q'][ipk, 1] # <-- q is the 0.25, 0.5, 0.75 quantile. 
        z_pk = margs[dim]['z'][ipk]

        print(A_pk, w_pk, z_pk)

        ax2.scatter(l_pk, z_pk, c='mediumseagreen')
        # print(A_pk)
        window_width = max(grid_dict['w']) * filter_window_factor
        ### this is a fudge; should be doing something more like marginal_A to get "best" slope and intercept parameters.
        m_pk, b_pk = filter.fit_baseline(ssc_table_null, GRID_KEYS[dim], l_pk, w_pk, A_pk,
                                        prof['sig'][ipk, dim], #<-- instead of prof should be marginalizing like with w.
                                        window_width, uncertainties=unc,
                                        precision_limits=None)

        xx = np.linspace(l_pk - (window_width/1000000), l_pk+(window_width/1000000), 400)
        ax.plot(xx, filter.generic_signal(xx, A_pk, w_pk, l_pk, m_pk, b_pk), 
                c='mediumseagreen',# if kk==zmax_idx else 'salmon', 
                lw=3)# if kk==zmax_idx else 1)       
        ax.set_xlim(-100,20)     
        ax.set_ylim(min(ssc_table_null[GRID_KEYS[dim]+"_noised"]), max(ssc_table_null[GRID_KEYS[dim]+"_noised"]))
    ax.set_ylabel(labels[dim])
    ax2.set_ylabel(r'$A/\sigma$')
    ax2.set_xlabel(r'$\phi_1$')

    # plt.savefig("figures/dr4_%s.pdf"%GRID_KEYS[dim])
# %%

fig, ax = plt.subplots()
ax.plot(grid_dict['l'], prof['A'][:,0]/prof['sig_A'][:,0])

# %%
# for all of the peaks plot best amps and widths --
dim=1
fig, ax = plt.subplots()
ax.scatter(w_meds[dim], margs[dim]['q'][:,1], c=grid_dict['l'])
ax.set_xscale('log')
# fig, axs = plt.subplots(3, 1, figsize=[4, 12], sharex=True)
# plt.subplots_adjust(wspace=0, hspace=0)
# for kk in range(3):
#     axs[kk].scatter(wmeds_per_dim[kk], np.abs(zs_per_dim[kk]), s=1, c='k', alpha=.3)
#     axs[kk].set_ylabel(r'SNR, dim %i' % kk)
#     axs[kk].set_xscale('log')
# axs[-1].set_xlabel('marginalized w (median)')
# # for ax in axs:
# #     ax.set_xscale('log')



# %%
### AT A CHOSEN PEAK WITH |z| ABOVE THE SNR THRESHOLD, PLOT JOINT POSTERIORS:
corner_key = 'pm_phi1'     # which dimension: 'phi2', 'pm_phi1', 'pm_phi2', 'v_gsr'
peak_idx = 0               # which peak passing the z99 test, ordered by |z| (0 = highest |z|, -1 = lowest)
corner_w_prior = 'flat'    # w prior for the posterior (margs above were made with 'flat')
w_lo = None #min(grid_dict['w'])                 # lower limit of the w axis [deg]
n_samples = 200000
rng = np.random.default_rng(0)

kc = filter._res_keys(res).index(corner_key)

# --- SNR test: keep peaks with |z| > z99s[kc], then rank survivors by |z|
pk_c = filter.rank_smooth_peaks(margs, k=k99s[kc], tol=0.1)
ipks_c = np.asarray(pk_c[kc]['peaks'])
ok = np.abs(margs[kc]['z'][ipks_c]) > z99s[kc]

if not ok.any():
    raise RuntimeError('no peak in %s has |z| > %.2f' % (corner_key, z99s[kc]))

cand = ipks_c[ok]
cand = cand[np.argsort(-np.abs(margs[kc]['z'][cand]))]   # sort good peaks highest -> lowest |z|
for ii, ip in enumerate(cand):
    print('  [%i] l = %.2f deg, z = %+.2f' % (ii, grid_dict['l'][ip], margs[kc]['z'][ip]))

il_c = cand[peak_idx]

l_c = grid_dict['l'][il_c]
print('%s: using good peak [%i] at l = %.2f deg (z = %+.2f), of %i good peaks'
      % (corner_key, peak_idx, l_c, margs[kc]['z'][il_c], ok.sum()))

# --- full (A, m, b) covariance at each (w, sig): rebuild the 3x3 normal matrix
# F = [u, xc, 1]^T diag(1/s2) [u, xc, 1] on the same stars gridsearch used
w_ax = np.asarray(grid_dict['w'], dtype=float)
sig_ax = filter._sig_grid(grid_dict, corner_key).astype(float)
n_w, n_s = len(w_ax), len(sig_ax)
xw, yw, ew = filter._window_data(ssc_table, corner_key, l_c, res['window_width'],
                                 uncertainties=unc)
xc = xw - l_c
ivar = 1.0 / (sig_ax[:, None]**2 + ew[None, :]**2)              # (n_s, n_star)
u_ = filter.generic_signal(xc[None, :], 1.0, w_ax[:, None])       # (n_w, n_star)
Suu, Sux, Su1 = u_**2 @ ivar.T, u_ @ (ivar*xc).T, u_ @ ivar.T       # (n_w, n_s)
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
import astropy.units as u
(50*u.pc.to(u.kpc) / 8.5) *u.radian.to(u.degree)
# %%
