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
# import functions as f
# import tsetse as tse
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
from astropy.table import Table,unique,vstack,join

from scipy.stats import qmc

import pickle

from astroquery.gaia import Gaia
from astropy.coordinates import SkyCoord, Galactocentric

# %%
#### log in to the Gaia archive (higher quota than anonymous). prompts for username/password, nothing stored in the repo.
from getpass import getpass
Gaia.login(user=input('Gaia archive username: '), password=getpass('Gaia archive password: '))


# %%
t_starkman = Table.read(repo_path+'/data/gd1_membership_likelhoods.ecsv', format='ascii.ecsv') ### will need to save this elsewhere later. 
# %%
# t=t_starkman[t_starkman['allstream (5%)']>0.5]

# sids = t['source id']

# #### query gaia data release 3 for these source IDs, add their right ascension, declination, proper motion uncertainties to the table t
# def query_gaia_source_ids(source_ids, catalog="gaiadr3.gaia_source"):
#     ids = Table({'source_id': np.asarray(source_ids, dtype=np.int64)})
#     query = f"""
#         SELECT g.source_id,
#                g.ra_error, g.dec_error, g.pmra_error, g.pmdec_error,
#                g.ra_dec_corr, g.pmra_pmdec_corr
#         FROM {catalog} AS g
#         JOIN tap_upload.ids AS u ON g.source_id = u.source_id
#     """
#     job = Gaia.launch_job_async(query, upload_resource=ids, upload_table_name="ids")
#     return job.get_results()

# results = query_gaia_source_ids(sids)

# results.rename_column('source_id', 'source id')
# t=t_starkman[t_starkman['allstream (5%)']>0.5]

# t = join(t, results, keys='source id', join_type='left')
# t.write(repo_path+'/data/gd1_dr3.fits', overwrite=True)

t = Table.read(repo_path+'/data/gd1_dr3.fits', format='fits')

# %%
#### solar reflex correction. the stored distances in t['coord'] are ~1/parallax (1-650 kpc), so they're
# not usable here; use a constant 8.5 kpc for every star (standard GD-1 choice in the literature).
# rv set to 0: it doesn't affect the corrected proper motions, only the corrected rv (which we don't use).
D_GD1 = 8.5 * u.kpc
galcen_frame = Galactocentric()  # astropy defaults, same as inputs.py

c_obs = SkyCoord(ra=t['coord'].ra, dec=t['coord'].dec, distance=np.full(len(t), D_GD1.value) * D_GD1.unit,
                 pm_ra_cosdec=t['coord'].pm_ra_cosdec, pm_dec=t['coord'].pm_dec,
                 radial_velocity=np.zeros(len(t)) * u.km/u.s, frame='icrs')
sc_obs = c_obs.transform_to(gc.GD1Koposov10)                                  # observed (heliocentric) pms
sc = gc.reflex_correct(c_obs, galactocentric_frame=galcen_frame).transform_to(gc.GD1Koposov10)  # reflex corrected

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

R = local_rotation_to_gd1(t['coord'])
assert np.allclose(R @ R.transpose(0, 2, 1), np.eye(2), atol=1e-8)  # should be a pure rotation

cov_pos_icrs = cov_2x2(t['ra_error'].quantity.to_value(u.mas), t['dec_error'].quantity.to_value(u.mas),
                       np.asarray(t['ra_dec_corr']))
cov_pm_icrs  = cov_2x2(t['pmra_error'].quantity.to_value(u.mas/u.yr), t['pmdec_error'].quantity.to_value(u.mas/u.yr),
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
ssc_table['phi2_noised'] = t['phi2'].quantity.to_value(u.deg)
ssc_table['pm_phi1_noised'] = t['pm_phi1_cosphi2'].quantity.to_value(u.mas/u.yr)
ssc_table['pm_phi2_noised'] = t['pm_phi2'].quantity.to_value(u.mas/u.yr)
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
#### precision cuts. obs_limit keeps stars with <key>_err <= limit. the defaults
# (filter.PRECISION_REQUIREMENTS_DICT) were tuned for the mocks; adjust here for real data.
precision_limits = {'phi2': 500 * u.microarcsecond.to(u.deg),  # deg
                    'pm_phi1': 0.5,                             # mas/yr
                    'pm_phi2': 0.5}                             # mas/yr
for key, lim in precision_limits.items():
    n_pass = np.sum(filter.obs_limit(ssc_table, key, precision_limit=lim))
    print("%-8s err <= %.3g: %i of %i stars pass (%.0f%%)" % (key, lim, n_pass, len(ssc_table), 100*n_pass/len(ssc_table)))

# %%
GRID_KEYS = ['phi2','pm_phi1','pm_phi2'] # the dimensions to search. no v_gsr in this data.
grid_dict = filter.make_grid_dict(ssc_table, phi1_range=None, grid_keys=GRID_KEYS,
                                  phys_width_max=0.5, n_points=200)

filter_window_factor = 3. # filter window half-width = filter_window_factor*max(w grid)
unc=True
# filter grid search
res = filter.gridsearch(grid_dict, ssc_table, uncertainties=unc,
                        filter_window_factor=filter_window_factor,
                        precision_limits=precision_limits,
                        min_stars=15, keys=GRID_KEYS)
margs = [filter.marginal_A(res, grid_dict, k) for k in tqdm(range(len(GRID_KEYS)))] 
w_meds = [filter.marginal_quantiles(res, grid_dict, k, keep='w', q=[0.5], w_prior='log')[0][:,0] for k in tqdm(range(len(GRID_KEYS)))]
prof = filter.profile_best(res, grid_dict)
 

peaks = filter.rank_smooth_peaks(margs, k=10, tol=0.1) #<-- idk exactly
allpeaks = [peaks[d]['peaks'] for d in range(len(GRID_KEYS))]
ghosts = filter.ghost_flags(margs, grid_dict, res, allpeaks,
                            rerun=True, ssc=ssc_table, uncertainties=unc,
                            w_prior='log'
                            )

# %%
for dim in range(3):
    print(dim)
    ipks = peaks[dim]['peaks']
    smooth = peaks[dim]['smooth']
    ghost_flags = ghosts[dim]['flag']

    fig, [ax,ax2] = plt.subplots(2,1,figsize=[8,6])
    ax.scatter(ssc_table['phi1'], ssc_table[GRID_KEYS[dim]], c='k', s=1)

    zs = np.abs(margs[dim]['z'][ipks])
    
    ax2.plot(grid_dict['l'],margs[dim]['z'], c='k', lw=1)

    false_alarm = (~smooth) | ghost_flags #|  (zs<5)#<-- or smth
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

        xx = np.linspace(l_pk - window_width, l_pk+window_width, 400)
        ax.plot(xx, filter.generic_signal(xx, A_pk, w_pk, l_pk, m_pk, b_pk), 
                c='mediumseagreen',# if kk==zmax_idx else 'salmon', 
                lw=3)# if kk==zmax_idx else 1)       
        # ax.set_xlim(-40,-20)     
# %%
z_thresh=5
peaks = filter.find_z_peaks(margs, z_thresh=z_thresh) # finds peaks in the amplitude (in units of its uncertainty) along the stream
# ghost tests from the shape of p(w | l). rerun=True searches the peaks with no parent
# again on a w grid extended past max(w), to see if p(w | l) follows the edge.
ghosts = filter.ghost_flags(margs, grid_dict, res, peaks,
                            rerun=True, ssc=ssc_table, uncertainties=unc,
                            precision_limits=precision_limits, min_stars=15)
show_ghosts = True # True: ghost-flagged peaks in light coral. False: hide them.

# make diagnostic figure.
fig, axs, _ = filter.plot_detections(res, grid_dict, ssc_table, 
                                     uncertainties=unc, precision_limits=precision_limits,
                                z_thresh=z_thresh, phi1_true=None,#phi1_true,
                                # subtract_poly=False, poly_deg=5,
                                # prog_subtracted=prog_subtracted,
                                keys=['phi2','pm_phi1', 'pm_phi2'],#, 'pm_phi1'],
                                # keep_peaks={'v_gsr':[16]},
                                margs=margs, 
                                prof=None, w_meds=None, peaks=peaks,
                                ghosts=ghosts, show_ghosts=show_ghosts)

# %%
fig, ax = plt.subplots(figsize=[8,3])
# ax.scatter(t['coord'].ra, t['coord'].dec, c='k', s=.1)
ax.scatter(t['phi1'], t['pm_phi1_cosphi2'], c='k', s=.1)
# %%
