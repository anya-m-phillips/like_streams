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
from scipy.interpolate import UnivariateSpline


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
# draft helper functions for quality-checking the peaks:

# %%
#--------------------------------------------------------------#
#   Generate an agama stream with no perturbation. roughly     #
#--------------------------------------------------------------#
orbit='gd1'

perturber_dict = {
    "mass":5e1,
    "scaleRadius":0.5,
    "truncationRadius":0.5,
    "b":1000000000000, # unprofessional.
    "v": 10000000000, # unprofessional.
    "t_impact":0.05 / tse.timeUnitGyr,
    'phi1_today':20,
    'b_trl':np.array([0,0,1]),
    'v_trl':np.array([1/np.sqrt(2),1/np.sqrt(2),0]),
    'ramp_frac':0.1 # idk
}
outdir = repo_path+"/data/null/"
# pert_dict_out = tse.gen_perturbed_stream(orbit,
#                                          perturber_dict,
#                                          fname='gd1',
#                                          Nstars=1000000, #<-- since I'm submitting as an array, idrc about making this a little slow...
#                                          save=True, 
#                                          outdir=outdir,
#                                          # outdir=OUTDIR+'%s/'%orbit,
#                                          mass_loss=True, 
#                                          tdis_gyr=0.25
#                                          )
# %%
with open(outdir+orbit, 'rb') as handle:
    pert_dict_out = pickle.load(handle)# %%
# %%
rng = np.random.default_rng(42)

ndraws = 10
stars_w, prog_w = pert_dict_out['stars_w'], pert_dict_out['prog_w'] #<-- eventually this will be something that I just get from Lucas. 
stars_w = stars_w[~np.isnan(stars_w).any(axis=1)] #<-- idk exactly how this happened but whatever. 

pert_loc = pert_dict_out['ssc_pert'].phi1.to(u.degree)[0]
pot_total = None
prog_mass = 1.12e4

# subtract a spline or something. 
stars_w_sub = rng.choice(stars_w, size=10000, replace=False, axis=0)
ssc_table, streamframe, track = inputs.inputs_galactocentric(stars_w_sub, prog_w, 
                                                            potential=pot_total, 
                                                            distance=None, #kpc
                                                            stream_frame=gc.GD1Koposov10,
                                                            subtract_orbit=True,
                                                            Glim=99, m_pop=prog_mass) 

# %%


# %%
ord = np.argsort(ssc_table['phi1'])

x = ssc_table['phi1'][ord]

for k in tqdm(filter.GRID_KEYS):

    y = ssc_table[k][ord]
    spl = UnivariateSpline(x, y, s=10000)

    xs = np.linspace(min(x), max(x), 10000)

    fig, ax = plt.subplots(figsize=[8,3])
    ax.scatter(ssc_table['phi1'], ssc_table[k], c='k', s=.05)
    ax.plot(xs, spl(xs))
# %%
### a big loop over 100 draws of the stream stars, saving the margs for later.

all_results = []
all_gds = []
all_margs = []
all_wmeds = []
all_profs = []
for j in range(ndraws):
    stars_w_sub = rng.choice(stars_w, size=10000, replace=False, axis=0)
    ssc_table, streamframe, track = inputs.inputs_galactocentric(stars_w_sub, prog_w, 
                                                                potential=pot_total, 
                                                                distance=None, #kpc
                                                                stream_frame=gc.GD1Koposov10,
                                                                subtract_orbit=True,
                                                                Glim=99, m_pop=prog_mass) 
    
    mask = (ssc_table['phi1']<-45) | (ssc_table['phi1']>-25)
    # fig, ax = plt.subplots(figsize=[8,3])
    # ax.scatter(ssc_table['phi1'][mask], ssc_table['phi2'][mask], s=.1, c='k')


    phi1_range = None #(-80, -60)



    grid_dict = filter.make_grid_dict(ssc_table, phi1_range=None, 
                                    grid_keys=filter.GRID_KEYS,
                                    wprior='log', #<-- sample this in log space, mathematically treat as flat in future computing of the posterior. 
                                    phys_width_max=1.5,
                                    phys_width_min=50*u.pc.to(u.kpc), 
                                    n_points=100)

    ### manually set the location grid
    dist_avg = np.mean(ssc_table['distance']) 
    wmin_physical = 50*u.pc.to(u.kpc)
    wmin_angle = wmin_physical / dist_avg * u.radian.to(u.degree)
    wmin = wmin_angle

    pl, pu = min(grid_dict['l']), max(grid_dict['l'])
    grid_dict['l'] = np.concatenate([np.arange(pl, -45, wmin), 
                                     np.arange(-25+wmin, pu+wmin, wmin)])


    all_gds.append(grid_dict)

    # filter grid search

    precision_limits = {'phi2': 500 * u.microarcsecond.to(u.deg),  # deg
                        'pm_phi1': 0.2,                             # mas/yr
                        'pm_phi2': 0.2}  
    for key, lim in precision_limits.items():
        n_pass = np.sum(filter.obs_limit(ssc_table, key, precision_limit=lim))
        print("%-8s err <= %.3g: %i of %i stars pass (%.0f%%)" % (key, lim, n_pass, len(ssc_table), 100*n_pass/len(ssc_table)))


    unc=True
    print("draw %i:"%j)
    res = filter.gridsearch(grid_dict, ssc_table[mask], uncertainties=unc,
                            filter_window_factor=3,
                            min_stars=15)
    all_results.append(res)
    margs = [filter.marginal_A(res, grid_dict, k, w_prior='flat') for k in tqdm(range(len(filter.GRID_KEYS)))] 
    w_meds = [filter.marginal_quantiles(res, grid_dict, k, keep='w', q=[0.5], w_prior='flat')[0][:,0] for k in tqdm(range(len(filter.GRID_KEYS)))]
    prof = filter.profile_best(res, grid_dict)

    all_margs.append(margs)
    all_wmeds.append(w_meds)
    all_profs.append(prof)

# %%
fp_dict = {
    # "results":all_results, #<-- makes the file WAY WAY WAY too big. 
    "grids":all_gds,
    "margs":all_margs,
    "wmeds":all_wmeds,
    "profs":all_profs
}
with open(outdir+orbit+"_fps", 'wb') as handle:
    pickle.dump(fp_dict, handle, protocol=pickle.HIGHEST_PROTOCOL)


with open(outdir+orbit+"_fps", 'rb') as handle:
    fp_dict = pickle.load(handle)



# %%


fig, axs = plt.subplots(4, 1,figsize=[4, 16], sharex=True)
plt.subplots_adjust(wspace=0, hspace=0)

zs_per_dim = [[],[],[],[]]
wmeds_per_dim = [[],[],[],[]]


runs_per_dim = [[],[],[],[]]

for j in range(ndraws):
    margs_here = all_margs[j]
    grid_dict_here = all_gds[j]
    pkdct = filter.rank_smooth_peaks(margs_here, k=10, tol=0.05)

    for kk in range(4):
        dim=kk
        ipks = pkdct[dim]['peaks']
        ls = grid_dict_here['l'][ipks] #<-- locations of peaks

        mask = (grid_dict_here['l']<-50) | (grid_dict_here['l']>-20)


        selection=(ls<-45) | (ls>-25)
        sel=mask

        zs_per_dim[dim]+=list(margs_here[dim]['z'][mask])
        wmeds_per_dim[dim]+=list(all_wmeds[j][dim][mask])

        ### ALSO WANT THE DISTRIBUTION OF PEAK 'k' values. 
        nleft, nright = pkdct[dim]['n_left'], pkdct[dim]['n_right']
        runs_per_dim[dim]+=list(nleft[selection])
        runs_per_dim[dim]+=list(nright[selection])

        axs[kk].plot(grid_dict_here['l'][mask], 
                     margs_here[dim]['z'][mask], 
                     lw=.5, c='k')
        axs[kk].axvline(-50, lw=1, c='k')
        axs[kk].axvline(-20, lw=1, c='k')
# %%
##### plot of amplitude z-score as a function of what the marginalized width is?

fig, axs = plt.subplots(4, 1, figsize=[4, 16], sharex=True)
plt.subplots_adjust(wspace=0, hspace=0)

for kk in range(4):
    axs[kk].scatter(wmeds_per_dim[kk], np.abs(zs_per_dim[kk]), s=1, c='k', alpha=.3)
    axs[kk].set_ylabel(r'SNR, dim %i' % kk)
axs[-1].set_xlabel('marginalized w (median)')
for ax in axs:
    ax.set_xscale('log')
# %%
fig, ax = plt.subplots(figsize=[8,3])
ax.scatter(ssc_table['phi1'], ssc_table['pm_phi1'], s=1, c='k')
# %%
fig, ax = plt.subplots()
zthresh99s = []
colors = ['red',
          'orange',
          'yellowgreen',
          'darkgreen']
for k, zs in enumerate(zs_per_dim):
    z99 = np.quantile(np.abs(zs), 0.99)
    zthresh99s.append(z99)
    ax.hist(np.abs(zs), bins=50, histtype='step', color=colors[k])
    ax.axvline(z99, color=colors[k])

run99s = []
fig, ax = plt.subplots()
for k, runs in enumerate(runs_per_dim):
    run99 = np.quantile(runs, 0.99)
    run99s.append(run99)
    ax.hist(np.abs(runs), bins=50, histtype='step', color=colors[k])
    ax.axvline(run99, color=colors[k], lw=1)
# %%
np.savetxt(outdir+orbit+"thresh.txt", np.array([zthresh99s, run99s]), fmt='%.18e', delimiter=' ', newline='\n', header='', footer='', comments='# ', encoding=None)
# %%
#----------------------------------------------#
#   okay great; next generate an actual perturbed stream and check 
#   against the 1% false alarm threshold..          
#-------------------------------------------------------------------------#

perturber_dict = {
    "mass":6e5,
    # "mass":1e7,
    "scaleRadius":0.1,
    "truncationRadius":0.01,
    "b":0, #1000000,
    "v": 50,
    "t_impact":0.25 / tse.timeUnitGyr,
    'phi1_today':20,
    # "phi1_today":6,
    'b_trl':np.array([0,1,0]),
    # 'v_trl':np.array([1/np.sqrt(2),1/np.sqrt(2),0]),
    'v_trl':np.array([1,0,0]),
    'ramp_frac':0.1 # idk
}
print("generating perturbed stream. ")
# one bad row (e.g. a NaN subrt, which agama refuses as a truncation radius) used to kill
# the task and lose the rest of the chunk. now it's logged and skipped.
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
                                                             Glim=3000, m_pop=prog_mass)


phi1_range = None # (-80, -60)
grid_dict = grid_dict = filter.make_grid_dict(ssc_table, 
                                            phi1_range=phi1_range,
                                            phys_width_min=25*u.pc.to(u.kpc), 
                                            phys_width_max=1,
                                            wprior='flat', #<-- need to figure out later whether this matters ! ! ! 
                                            n_points=100)

# filter grid search
unc=False
res = filter.gridsearch(grid_dict, ssc_table, uncertainties=unc,
                        filter_window_factor=3,
                        min_stars=15)
margs = [filter.marginal_A(res, grid_dict, k) for k in tqdm(range(len(filter.GRID_KEYS)))] 
w_meds = [filter.marginal_quantiles(res, grid_dict, k, keep='w', q=[0.5], w_prior='flat')[0][:,0] for k in tqdm(range(len(filter.GRID_KEYS)))]
prof = filter.profile_best(res, grid_dict)
# %%
fig, ax = plt.subplots(figsize=[8,3])
ax.scatter(ssc_table['phi1'], ssc_table['v_gsr'], c='k', s=.1)
# ax.plot(grid_dict['l'], w_meds[3])
# ax.axvline(pert_loc.value, c='k', lw=1)
# %%
#    checking quality of the peaks. 
fig, ax = plt.subplots()

for dim in range(4):
    if dim!=3:
        continue

    fp_thresh = zthresh99s[dim]

    run_thresh = run99s[dim]
    print(run_thresh)
    ax.axhspan(-fp_thresh, fp_thresh, color='k', alpha=0.1)
    peaks = filter.rank_smooth_peaks(margs, k=run_thresh, tol=0.1) #<-- ??? 
    allpeaks = [peaks[d]['peaks'] for d in range(4)]
    dimpeaks = peaks[dim]

    ghosts = filter.ghost_flags(margs, grid_dict, res, allpeaks,
                                rerun=True, ssc=ssc_table, uncertainties=unc,
                                verbose=False, w_prior='log')

    ghost_flags = ghosts[dim]['flag']



    ax.plot(grid_dict['l'], margs[dim]['z'], c='k', lw=1)



    for jj, p in enumerate(dimpeaks['peaks']):
        if ghost_flags[jj]:
            continue
        z = dimpeaks['z'][jj]
        smooth = dimpeaks['smooth'][jj]
        ax.scatter(grid_dict['l'][p], z, 
                c='mediumseagreen' if smooth else 'coral')

# %%

# z_thresh = 0
z_thresh = zthresh99s[-1]
peaks = filter.find_z_peaks(margs, z_thresh=z_thresh) # finds peaks in the amplitude (in units of its uncertainty) along the stream
# ghost tests from the shape of p(w | l). rerun=True searches the peaks with no parent
# again on a w grid extended past max(w), to see if p(w | l) follows the edge.
ghosts = filter.ghost_flags(margs, grid_dict, res, peaks,
                            rerun=True, ssc=ssc_table, uncertainties=unc)
show_ghosts = True # True: ghost-flagged peaks in light coral. False: hide them.

# make diagnostic figure.
fig, axs, _ = filter.plot_detections(res, grid_dict, ssc_table, 
                                     uncertainties=unc,
                                z_thresh=z_thresh, phi1_true=None,#phi1_true,
                                # subtract_poly=False, poly_deg=5,
                                # prog_subtracted=prog_subtracted,
                                keys=['phi2','pm_phi1', 'v_gsr'],#, 'pm_phi1'],
                                # keep_peaks={'v_gsr':[16]},
                                margs=margs, 
                                prof=None, w_meds=None, peaks=peaks,
                                ghosts=ghosts, show_ghosts=show_ghosts)

fs=15
axs[0,0].set_title("all stream data", fontsize=fs)
axs[0,1].set_title(r"Maximum likelihood amplitudes after marginalizing", fontsize=fs)
axs[0,2].set_title(r"Noised, $G<22, ~\rm Via~\sigma_{\rm RV}<5\rm km/s$", fontsize=fs)
# axs[-1,-1].set_ylim(-50,50)
# %%
