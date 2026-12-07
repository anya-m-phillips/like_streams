# %%
import os

# import agama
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
from scipy.interpolate import CubicSpline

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
from astropy.table import Table,unique,vstack,join

from scipy.stats import qmc

import pickle

from astroquery.gaia import Gaia
from astropy.coordinates import SkyCoord, Galactocentric
import h5py
# %%
file = repo_path+'/data/streammem_members_v2.0.1.h5'
with h5py.File(file, 'r') as f:
    members = Table(f['members'][:])   # 35,539 rows
    null    = Table(f['null'][:])      # 136 rows
    streams = Table(f['streams'][:])   # 17 rows
    attrs   = dict(f.attrs)            # catalog metadata (clean_rule, threshold_rule, version, ...)
# %%
# def run_fp_experiment(ndraws=15, pls=None): #<-- only works for gd1 orbits for now, idk. 
#     orbit='gd1'

#     perturber_dict = {
#         "mass":5e1,
#         "scaleRadius":0.5,
#         "truncationRadius":0.5,
#         "b":1000000000000, # unprofessional.
#         "v": 10000000000, # unprofessional.
#         "t_impact":0.05 / tse.timeUnitGyr,
#         'phi1_today':20,
#         'b_trl':np.array([0,0,1]),
#         'v_trl':np.array([1/np.sqrt(2),1/np.sqrt(2),0]),
#         'ramp_frac':0.1 # idk
#     }

#     print("generating well-sampled unperturbed steram")
#     pert_dict_out = tse.gen_perturbed_stream(orbit,
#                                             perturber_dict,
#                                             fname=None,
#                                             Nstars=100000, #<-- since I'm submitting as an array, idrc about making this a little slow...
#                                             save=False, outdir=None,
#                                             # outdir=OUTDIR+'%s/'%orbit,
#                                             mass_loss=True, tdis_gyr=0.1
#                                             )

#     rng = np.random.default_rng(42)

#     stars_w, prog_w = pert_dict_out['stars_w'], pert_dict_out['prog_w'] #<-- eventually this will be something that I just get from Lucas. 
#     pot_total = None
#     prog_mass = 1.2e4

#     print("running the filter over %i draws"%ndraws)
#     all_results = []
#     all_gds = []
#     all_margs = []
#     all_wmeds = []
#     all_profs = []
#     for j in range(ndraws):
#         stars_w_sub = rng.choice(stars_w, size=10000, replace=False, axis=0)
#         ssc_table, streamframe, track = inputs.inputs_galactocentric(stars_w_sub, prog_w, 
#                                                                     potential=pot_total, 
#                                                                     distance=None, #kpc
#                                                                     stream_frame=gc.GD1Koposov10,
#                                                                     subtract_orbit=True,
#                                                                     Glim=22, m_pop=prog_mass) 
#         print(len(ssc_table))
#         phi1_range = (-100, -50)
#         grid_dict = filter.make_grid_dict(ssc_table, 
#                                                     phi1_range=phi1_range,
#                                                     phys_width_max=0.3,
#                                                     wprior='log', #<-- need to figure out later whether this matters ! ! ! 
#                                                     n_points=100)

#         all_gds.append(grid_dict)

#         precision_limits=pls
#         for key, lim in precision_limits.items():
#             n_pass = np.sum(filter.obs_limit(ssc_table, key, precision_limit=lim))
#             print("%-8s err <= %.3g: %i of %i stars pass (%.0f%%)" % (key, lim, n_pass, len(ssc_table), 100*n_pass/len(ssc_table)))


#         # filter grid search
#         unc=True
#         print("draw %i:"%j)
#         res = filter.gridsearch(grid_dict, ssc_table, uncertainties=unc,
#                                 filter_window_factor=3,
#                                 min_stars=15, precision_limits = pls)
#         all_results.append(res)
#         margs = [filter.marginal_A(res, grid_dict, k) for k in tqdm(range(len(filter.GRID_KEYS)))] 
#         w_meds = [filter.marginal_quantiles(res, grid_dict, k, keep='w', q=[0.5], w_prior='log')[0][:,0] for k in tqdm(range(len(filter.GRID_KEYS)))]
#         prof = filter.profile_best(res, grid_dict)

#         all_margs.append(margs)
#         all_wmeds.append(w_meds)
#         all_profs.append(prof)
   
#     print("retrieving null thresholds in unpertrubed region. ")
#     zs_per_dim = [[],[],[],[]]


#     runs_per_dim = [[],[],[],[]]

#     for j in range(ndraws):
#         margs_here = all_margs[j]
#         grid_dict_here = all_gds[j]
#         pkdct = filter.rank_smooth_peaks(margs_here, k=10, tol=0.1)

#         for kk in range(4):
#             dim=kk
#             selection = grid_dict_here['l']<=-55
#             zs_per_dim[dim]+=list(margs_here[dim]['z'][selection])


#             ### ALSO WANT THE DISTRIBUTION OF PEAK 'k' values. 
#             nleft, nright = pkdct[dim]['n_left'], pkdct[dim]['n_right']
#             ipks = pkdct[dim]['peaks']
#             ls = grid_dict_here['l'][ipks]
#             sel = ls<=-55
#             runs_per_dim[dim]+=list(nleft[sel])
#             runs_per_dim[dim]+=list(nright[sel])

#     zthresh99s = []
#     for k, zs in enumerate(zs_per_dim):
#         z99 = np.nanquantile(np.abs(zs), 0.99)
#         print(zs)
#         zthresh99s.append(z99)


#     run99s = []
#     for k, runs in enumerate(runs_per_dim):
#         run99 = np.quantile(runs, 0.99)
#         run99s.append(run99)


#     return zthresh99s, run99s


# %%
s = members[members['stream']=='GD-1']
print(len(s))
clean = (
    (s["p_mem"] > 0.9)                       # or a threshold read off /null for your purity target
    & ~s["in_progenitor"]                    # drop the bound cluster (Pal 5, NGC 6397, ...)
    & (s["dup_flag"] == 0) & ~s["uninf_astrom"] # duplicates; pm error > 1 mas/yr
    & ~(s["ruwe"] > 1.4)                     # keeps NaN RUWE (SEAPipe/NSS astrometry)
    & (s['p_thin']>0.5) # remove cocoon?
)

t = s[clean]
print(len(t))
### fudge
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


# %%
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



# %%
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
fig, ax = plt.subplots(figsize=[8,2])
ax.scatter(ssc_table['phi1'], ssc_table['pm_phi1'], c=ssc_table['pm_phi1_err'], s=10)
# %%
#### precision cuts. obs_limit keeps stars with <key>_err <= limit. the defaults
# (filter.PRECISION_REQUIREMENTS_DICT) were tuned for the mocks; adjust here for real data.
precision_limits = {'phi2': 500 * u.microarcsecond.to(u.deg),  # deg
                    'pm_phi1': 0.2,                             # mas/yr
                    'pm_phi2': 0.2}                             # mas/yr
for key, lim in precision_limits.items():
    n_pass = np.sum(filter.obs_limit(ssc_table, key, precision_limit=lim))
    print("%-8s err <= %.3g: %i of %i stars pass (%.0f%%)" % (key, lim, n_pass, len(ssc_table), 100*n_pass/len(ssc_table)))

# %%
# z99s, k99s = run_fp_experiment(ndraws=10, pls=precision_limits)
# z99s, k99s = np.loadtxt(repo_path+'/data/fp_experiment_noiseless.txt') #<-- from noiseless data but whatever. 
z99s, k99s = np.loadtxt(repo_path+"/data/null/gd1thresh.txt")
# %%

(2/8.5) * u.radian.to(u.degree)

# %%
wprior = 'flat'
GRID_KEYS = ['phi2','pm_phi1','pm_phi2'] # the dimensions to search. no v_gsr in this data.
grid_dict = filter.make_grid_dict(ssc_table, phi1_range=None, 
                                  grid_keys=GRID_KEYS,
                                  wprior='log', #<-- sample this in log space, mathematically treat as flat in future computing of the posterior. 
                                  phys_width_max=2.,
                                  phys_width_min=50*u.pc.to(u.kpc), 
                                  n_points=100)

filter_window_factor = 3. # filter window half-width = filter_window_factor*max(w grid)
unc=True
# filter grid search
res = filter.gridsearch(grid_dict, ssc_table, uncertainties=unc,
                        filter_window_factor=filter_window_factor,
                        precision_limits=precision_limits,
                        min_stars=200, keys=GRID_KEYS)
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
    ax.scatter(ssc_table['phi1'], ssc_table[GRID_KEYS[dim]], c='k', s=1)

    zs = np.abs(margs[dim]['z'][ipks])
    
    ax2.plot(grid_dict['l'],margs[dim]['z'], c='k', lw=1)

    false_alarm = (zs<z99s[dim]) | ghost_flags#(~smooth) #| ghost_flags |  #<-- or smth
    ax2.axhspan(-z99s[dim], z99s[dim], color='k', alpha=0.1)
    for kk, ipk in enumerate(ipks):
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
        m_pk, b_pk = filter.fit_baseline(ssc_table, GRID_KEYS[dim], l_pk, w_pk, A_pk,
                                        prof['sig'][ipk, dim], #<-- instead of prof should be marginalizing like with w.
                                        window_width, uncertainties=unc,
                                        precision_limits=None)

        xx = np.linspace(l_pk - (window_width/10), l_pk+(window_width/10), 400)
        ax.plot(xx, filter.generic_signal(xx, A_pk, w_pk, l_pk, m_pk, b_pk), 
                c='mediumseagreen',# if kk==zmax_idx else 'salmon', 
                lw=1)# if kk==zmax_idx else 1)       
        # ax.set_xlim(-40,-20)     
    ax.set_ylabel(labels[dim])
    ax2.set_ylabel(r'$A/\sigma$')
    ax2.set_xlabel(r'$\phi_1$')

    # plt.savefig('figures/dr4_%s.pdf'%GRID_KEYS[dim])
# %%
