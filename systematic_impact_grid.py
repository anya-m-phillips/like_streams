# this will generate a giant table of impact properties to simulate
# and systematically test out what the filter is sensitive to. 
# first look at vedant's impact table for sensible choices of the
# halo profile. 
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
prog_tab = Table.read(repo_path+'/data/FINAL_ics_nolmc.csv') #<-- TODO: get this but actual conditions with LMC from vedant. 
agama.setUnits(length=1, velocity=1, mass=1)   # kpc, km/s, Msun
_tu = agama.getUnits()['time']
# timeUnitGyr = agama.getUnits()['time'] / 1e3  # time unit is 1 kpc / (1 km/s)
timeUnitMyr = getattr(_tu, 'value', _tu)     # 977.79
timeUnitGyr = timeUnitMyr / 1e3            # 0.9778
KMS_TO_KPCMYR = (u.km/u.s).to(u.kpc/u.Myr)   # agama velocities -> jake units
# print('time unit: %.3f Gyr' % timeUnitGyr)
o = f.extended_grid_info()

rng = np.random.default_rng(42)
t_sub = Table.read(repo_path+"/data/impacts_withlmc_full.csv")
# t_sub = Table.read('/n/home02/amphillips/THE_STREAM_IMPACT_EXPLORER/data/impacts_withlmc_full.csv') #<-- on cannon, need to use the scratch repo.
# %%
# #   plotting distributions of impact properties 
# plot_cols = ['vtot',
#              'b',
#              'mass',
#              'subrs',
#              'subrt',
#              'what_t','what_r','what_L',
#              'bhat_t','bhat_r','bhat_L',
#              'timpact_gyr']

# for col in tqdm(plot_cols):
#     fig, ax = plt.subplots()
#     ax.hist(t_sub[col], bins=100)
#     ax.set_xlabel(col)
# %%
#------------------------------------------------#
#   choosing a typical tidal truncation          #
#------------------------------------------------#
rt = t_sub['subrt']
rs = t_sub['subrs']
rt_rs = rt/rs
mean_log = np.nanmean(np.log10(rt_rs))
# fig, ax = plt.subplots()
# ax.hist(rt_rs, bins=100)
# ax.axvline(mean_log)
rt_rs_fixed = 10**mean_log #<-- rs will be 10x the truncation radius. seems typical even if there's a long tail. 
# %%
#------------------------------------------------#
#   choosing a mass-scale radius relation        #
#------------------------------------------------#
def chandra_r50(Msub):
    return 0.4 * (Msub/1e7)**0.4

# fig, ax = plt.subplots()
# ax.scatter(t_sub['mass'], t_sub['subrs'], s=1, c='k', rasterized=True)

# x = np.logspace(6, 9, 10)
# y = chandra_r50(x)
# ax.plot(x, y, c='r')
# ax.set_xscale("log")
# ax.set_yscale('log')

####    that seems to work great. there's also intrinsic scatter of 0.17dex; 
####    will not worry here. 
####    about luckiness with overdense subhalos
# %%
#--------------------------------------------------#
#    getting the right distribution in impact      #
#       geometries -- w and b moving in circles?   #
#--------------------------------------------------#

def impact_directions(theta, phi):
    """
    b_trl, w_trl on the (t, r, L) triad. theta: azimuth of b-hat in the
    e2-e3 plane (0 = radially outward). phi: angle of w-hat from e1 within
    the plane perp to b-hat (180 deg = head-on).
    """
    theta, phi = np.broadcast_arrays(theta, phi)
    b_trl = np.stack([np.zeros_like(theta), np.cos(theta), np.sin(theta)], axis=-1)
    w_trl = np.stack([np.cos(phi), -np.sin(phi)*np.sin(theta), np.sin(phi)*np.cos(theta)], axis=-1)
    return b_trl, w_trl

n_theta, n_phi = 8, 8
theta = np.arange(n_theta) * 2*np.pi/n_theta            # includes pure radial / pure out-of-plane
phi   = (np.arange(n_phi) + 0.5) * 2*np.pi/n_phi        # half-step offset: avoids phi = 0, 180 deg
TH, PH = np.meshgrid(theta, phi, indexing='ij')         # PUT THETA, PHI ON A  GRID!!! 

b_trl, w_trl = impact_directions(TH.ravel(), PH.ravel())  # -> perturber_dict['b_trl'], ['v_trl']
# %%
#---------------- DECIDING ON THE GRID POINTS HERE ------------#

#### OPTION ONE, I [ICK THE GRID POINTS. NOT USING]
# #### sampled halo masses
# mass_array = np.array(
#     [1e5*i for i in range(1,10)]+
#     [1e6*i for i in range(1,10)]+
#     [1e7*i for i in range(1, 6)]#+[1e8]
# )
# # ...which imply halo scale and truncation radii... could also do this at the end. 
# # grid points for b and w. 
# b_array = np.arange(0, 6, 1)
# w_array = np.arange(50, 300, 50)

# # impact time array... just going for 0-3 Gyr. 
# timpact_array = np.round(np.arange(-3, 0, 0.2),1)

# print(len(b_trl)*len(mass_array)*len(b_array)*len(w_array)*len(timpact_array)/1e5)
# # %%
# igeo = np.arange(len(b_trl))     # one integer per (theta, phi) pair
# M, B, W, IGEO, T = np.meshgrid(mass_array.ravel(), b_array, w_array, igeo, timpact_array,
#                                indexing='ij')
# M, B, W, IGEO, T = (a.ravel() for a in (M, B, W, IGEO, T))

# bt, wt = b_trl[IGEO], w_trl[IGEO]   # (N, 3) each, pairs intact
# subrs = chandra_r50(M)

# grid = Table({
#     'ID': np.arange(M.size),
#     'mass': M, 'subrs': subrs, 'subrt': rt_rs_fixed*subrs,
#     'b': B, 'vtot': W, 'timpact_gyr': T,
#     'bhat_t': bt[:,0], 'bhat_r': bt[:,1], 'bhat_L': bt[:,2],
#     'what_t': wt[:,0], 'what_r': wt[:,1], 'what_L': wt[:,2],
#     'theta': TH.ravel()[IGEO], 'phi': PH.ravel()[IGEO],   # keep these: they're what you'll plot against
# })

# %%
###     OPTION 2: QUASI-MONTE CARLO TO EVENLY SAMPLE THE PARAMETER SPACE 
#       without running out of memory or generating an un-mock-able number of impacts...
def phi_from_uniform(u, cos_max=1.):
    """map u ~ U[0,1) to phi in [0, 2pi) with p(phi) ∝ |sin phi|: w-hat isotropic, and
    b-hat = ±(e1 x w-hat)/|e1 x w-hat| equally often. cos_max < 1 also removes
    |cos phi| > cos_max (near-parallel/antiparallel), uniform in cos phi inside that."""
    u = np.asarray(u)
    first = u < 0.5
    c = np.where(first, cos_max*(1 - 4*u), cos_max*(4*u - 3))
    return np.where(first, np.arccos(c), 2*np.pi - np.arccos(c))

PARAM_RANGES = {
    'log10_mass':   (6.,7.),            # Msun
    'log10_b':      (-2, 1),            #kpc
    'vtot':         (50., 200.),        # km/s
    'timpact_gyr':  (-1.5, -0.05),      # Gyr, catalog sign
    'theta':        (0., 2*np.pi),      # azimuth of bhat in r, L or e2, e3
    # 'phi':          (0., 2*np.pi)       # what from e1 in the plane perpendicular to bhat
    'u_phi':        (0., 1.)            # i want phi to be isotropic. 
}
names  = list(PARAM_RANGES)
lo, hi = np.array(list(PARAM_RANGES.values())).T

# initialize nthe sampler
sampler = qmc.Sobol(d=len(names), scramble=True, seed=42)   # scipy 1.14: `seed=`, not `rng=`
un = sampler.random_base2(m=14)          # 2**14 points in [0,1)^6
p = dict(zip(names, qmc.scale(un, lo, hi).T))

mass  = 10**p['log10_mass']
subrs = chandra_r50(mass)

p['phi'] = phi_from_uniform(p['u_phi'])   
b_trl, w_trl = impact_directions(p['theta'], p['phi'])

PHI1_TODAY=20 #<-- idk, 

grid = Table({
    'ID': np.arange(len(mass)),
    'mass': mass, 'subrs': subrs, 'subrt': rt_rs_fixed*subrs,
    'b': 10**p['log10_b'], 'vtot': p['vtot'], 'timpact_gyr': p['timpact_gyr'],
    # 'phi1_impact': np.full(len(mass), PHI1_TODAY),   # JAKE-frame deg here (it's fed in as phi1_today)
    'bhat_t': b_trl[:,0], 'bhat_r': b_trl[:,1], 'bhat_L': b_trl[:,2],
    'what_t': w_trl[:,0], 'what_r': w_trl[:,1], 'what_L': w_trl[:,2],
    'theta': p['theta'], 'phi': p['phi'],
})

#### SAVE THIS AS AN ASTROPY TABLE MAYBE. 
# %%
#------------------------------------------------------#
#   generating some impacts that are representative    #
#   of the parameter space we will search and try to   #
#   filter for impacts in.                             #
#------------------------------------------------------#
# for each parameter, pick the median value, vary the others, plot the impacts. 
#   grid should be in subhalo (log)mass, (log)b, vtot, timpact, theta, phi
#   for the phi impact, make the fiducial a fully perpendicular impact. 

phi1_impact = 15
m_vals = np.logspace(PARAM_RANGES['log10_mass'][0], PARAM_RANGES['log10_mass'][1], 5)
# b_vals = np.logspace(PARAM_RANGES['log10_b'][0], PARAM_RANGES['log10_b'][1], 5)
b_vals = np.array([1, 5, 15, 25, 50]) * u.pc.to(u.kpc) # bonaca spur and gap gd1 paper
vtot_vals = np.linspace(PARAM_RANGES['vtot'][0], PARAM_RANGES['vtot'][1], 5)
# timpact_vals = np.linspace(PARAM_RANGES['timpact_gyr'][0], PARAM_RANGES['timpact_gyr'][1], 5)
timpact_vals = -np.linspace(0.05, 0.25, 5)
# theta_vals = np.linspace(0.1*9*np.pi, 0.9*9*np.pi, 5)
u_theta_vals = np.linspace(0.05, 0.45, 5)
theta_vals = phi_from_uniform(u_theta_vals)
# u_phi_vals = np.linspace(0.25, 0.75, 5)
u_phi_vals = np.linspace(0.05, 0.45, 5)
phi_vals = phi_from_uniform(u_phi_vals) # a little dumb. whatever.   

# one column per parameter; the 5 values that column sweeps through.
#   dict order = column order in the plot (timpact far left).
SWEEP = {
    'timpact_gyr': timpact_vals,
    'mass':        m_vals,
    'b':           b_vals,
    'vtot':        vtot_vals,
    'theta':       theta_vals,
    'phi':         phi_vals,
}
# index of the fiducial value in each 'vals' array: the middle one, except t_impact,
#   where the fiducial is the most recent impact (timpact_vals[0], the top row).
I_FID = {k: 2 for k in SWEEP}
I_FID['timpact_gyr'] = 0
FIDUCIAL = {k: v[I_FID[k]] for k, v in SWEEP.items()}

def make_perturber_dict(mass, b, vtot, timpact_gyr, theta, phi, phi1_today=phi1_impact,
                        ramp_frac=0.1, rt_rs=rt_rs_fixed):
    """same recipe as the scratch cell below, but from raw parameter values instead of a grid row.
    b_trl/v_trl are recomputed from (theta, phi) here, so varying theta holds phi at the
    fiducial value (and vice versa) rather than pairing theta_vals[i] with phi_vals[i]."""
    subrs = chandra_r50(mass)
    b_hat, w_hat = impact_directions(theta, phi)    # scalars in -> shape (3,) out
    return {
        "mass": mass,
        "scaleRadius": subrs,
        "truncationRadius": rt_rs*subrs,
        "b": b,
        "v": vtot,
        "t_impact": -timpact_gyr / timeUnitGyr,     # catalog sign is negative; agama wants time-ago > 0
        'phi1_today': phi1_today,
        'b_trl': b_hat,
        'v_trl': w_hat,
        'ramp_frac': ramp_frac,
    }

# %%
# generate the perturbed streams. results are cached by parameter tuple, so
#   (a) the fiducial impact (one panel in every column, see I_FID) is only run once -> 25 runs, not 30
#   (b) re-running this cell after a crash / interrupt picks up where it left off.
# every setting that changes the generated stream but isn't a SWEEP parameter goes in here,
#   and into the cache key -- otherwise changing e.g. Nstars silently reuses old streams.
PERT_KW = dict(phi1_today=phi1_impact, ramp_frac=0.1, rt_rs=rt_rs_fixed)   # -> make_perturber_dict
GEN_KW  = dict(Nstars=10000, mass_loss=True, tdis_gyr=0.1)                 # -> gen_perturbed_stream

def sweep_key(params):
    """cache key: the SWEEP parameters (in SWEEP order) + every generation setting."""
    return (tuple(params[k] for k in SWEEP)
            + tuple(sorted(PERT_KW.items())) + tuple(sorted(GEN_KW.items())))

# if 'sweep_results' not in globals():
#     sweep_results = {}

# jobs = []
# for col, vals in SWEEP.items():
#     for i, val in enumerate(vals):
#         jobs.append(sweep_key(dict(FIDUCIAL, **{col: val})))
# jobs = list(dict.fromkeys(jobs))                        # dedupe, keep order

# for key in tqdm(jobs):
#     if key in sweep_results:
#         continue
#     pdict = make_perturber_dict(**dict(zip(SWEEP, key)), **PERT_KW)   # by name: SWEEP order != arg order
#     out = tse.gen_perturbed_stream('gd1', pdict, fname=None,
#                                    save=False, outdir=None, **GEN_KW)
#     ssc_tab, _, _ = inputs.inputs_galactocentric(out['stars_w'], out['prog_w'], Glim=None,
#                                                  stream_frame=gc.GD1Koposov10)
#     sweep_results[key] = {
#         'phi1': np.asarray(ssc_tab['phi1']),
#         'v_gsr': np.asarray(ssc_tab['v_gsr']),
#         'pm_phi1':np.asarray(ssc_tab['pm_phi1']),
#         'phi1_pert': out['ssc_pert'].phi1.to(u.degree).value,
#     }

# print("done looping; saving results...")
# with open('sweep', 'wb') as handle:
#     pickle.dump(sweep_results, handle, protocol=pickle.HIGHEST_PROTOCOL)

with open('sweep', 'rb') as handle:
    sweep_results = pickle.load(handle)

# %%
# plot: each column varies one parameter, the other five held at FIDUCIAL.
COL_LABELS = {
    'mass':        (r'$M_{\rm sub}$',      lambda v: r'$%.2f\times 10^6~M_{\odot}$' % (v/1e6)), # r'$10^{%.2f}\,M_\odot$' % np.log10(v)),
    'b':           (r'$b$',                lambda v: '%i pc' % int(v*u.kpc.to(u.pc))),
    'vtot':        (r'$w$',                lambda v: '%.0f km/s' % v),
    'timpact_gyr': (r'$t_{\rm impact}$',   lambda v: '%.2f Gyr' % v),
    'theta':       (r'$\theta$',           lambda v: r'%.0f$^\circ$' % np.degrees(v)),
    'phi':         (r'$\phi$',             lambda v: r'%.0f$^\circ$' % np.degrees(v)),
}

nrow, ncol = len(m_vals), len(SWEEP)
fig, axs = plt.subplots(nrow, ncol, figsize=[3*ncol, 3*nrow], sharex=True, sharey=True)
plt.subplots_adjust(wspace=0, hspace=0)
for j, (col, vals) in enumerate(SWEEP.items()):
    name, fmt = COL_LABELS[col]
    axs[0, j].set_title('vary %s' % name)
    for i, val in enumerate(vals):
        ax = axs[i, j]
        res = sweep_results[sweep_key(dict(FIDUCIAL, **{col: val}))]
        ax.scatter(res['phi1'], res['v_gsr'], c='k', s=.05, rasterized=True)
        # ax.axvline(res['phi1_pert'], c='r', lw=1)
        ax.text(0.03, 0.92, '%s = %s' % (name, fmt(val)), transform=ax.transAxes,
                va='top', fontsize=10,
                color='C0' if i == I_FID[col] else 'k')   # fiducial panel in blue
        if j == 0:
            ax.set_ylabel(r'$v_{\rm GSR}$ [km/s]')
        if i == nrow-1:
            ax.set_xlabel(r'$\phi_1$ [deg]')

        ax.set_xlim(-80, -40)
        ax.set_ylim(-15,15)
        ax.set_box_aspect(1)

fid_str = ', '.join('%s=%s' % (COL_LABELS[k][0], COL_LABELS[k][1](v)) for k, v in FIDUCIAL.items())
# fig.suptitle('fiducial: ' + fid_str, y=1.0)
fig.tight_layout()
# fig.savefig(repo_path+'/figures/impact_sweep_grid.png', dpi=150, bbox_inches='tight')



# %%
#       scratch / tests. 
### try generating a stream, idk....
slow = grid['vtot']<200
close = grid['b']<1
massive = grid['mass']>1e6

use = grid[slow & close & massive]
row = use[10]
print(row['mass']/1e7, 
      row['timpact_gyr'], 
      row['what_t'],
      row['vtot'],
      row['b'])


perturber_dict = {
    "mass":row['mass'],
    "scaleRadius":row['subrs'],
    "truncationRadius":row['subrt'],
    "b":row['b'],
    "v": row["vtot"]/3,
    # "t_impact":-row["timpact_gyr"] / timeUnitGyr,
    "t_impact":0.2 / timeUnitGyr,
    'phi1_today':15,
    'b_trl':np.array([row['bhat_t'], row['bhat_r'], row['bhat_L']]),
    'v_trl':np.array([row['what_t'], row['what_r'], row['what_L']]),
    'ramp_frac':0.1 # idk
}

pert_dict_out = tse.gen_perturbed_stream('gd1',
                                        perturber_dict,
                                        fname=None,
                                        Nstars=1000, #<-- since I'm submitting as an array, idrc about making this a little slow...
                                        save=False, outdir=None,
                                        # outdir=OUTDIR+'%s/'%orbit,
                                        mass_loss=True, tdis_gyr=0.1
                                        )
# TO-DO EDIT gen_perturbed_stream wrapper so that the pert_location_today (galactocentric coords) can be returned. 

stars_w, prog_w = pert_dict_out['stars_w'], pert_dict_out['prog_w']
ssc_table, streamframe, track = inputs.inputs_galactocentric(stars_w, prog_w, Glim=None,
                                                             stream_frame=gc.GD1Koposov10) #<-- i think this should work so i don't have to fit a streamframe. 

fig, ax = plt.subplots(figsize=[8,3])
ax.scatter(ssc_table['phi1'],
           ssc_table['v_gsr'],
           c='k', s=0.1)
ax.axvline(pert_dict_out['ssc_pert'].phi1.to(u.degree).value, c='r', lw=1)

# ax.set_ylim(-10.0, 10.0)
# %%
