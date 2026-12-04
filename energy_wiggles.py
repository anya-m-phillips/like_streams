# %%
import os
import glob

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
# generate a perturbed stream in the milky way potential
orbit='gd1'
#  example of good perturbation that i generate
perturber_dict = {
    "mass":3e6,
    "scaleRadius":1.,
    "truncationRadius":0.1,
    "b":1, #1000000,
    "v": 100,
    "t_impact":1 / tse.timeUnitGyr,
    'phi1_today':15,
    # "phi1_today":6,
    'b_trl':np.array([0,1,0]),
    # 'v_trl':np.array([1/np.sqrt(2),1/np.sqrt(2),0]),
    'v_trl':np.array([0,1,0]),
    'ramp_frac':0.1 # idk
}
pert_dict_out = tse.gen_perturbed_stream(orbit,
                                         perturber_dict,
                                         fname=None,
                                         Nstars=3000, #<-- since I'm submitting as an array, idrc about making this a little slow...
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
                                                             Glim=99, m_pop=prog_mass) # TODO: LET THE SSP TOTAL MASS CHANGE!

mwp = repo_path+"/data/MWPotential2014.ini"
pot = agama.Potential(mwp)
# %%
# reorder stars_w to align with ssc_table. 
idx = np.asarray(ssc_table['pid_row'])


# compute the energies of the stars; subtract the energy of the progenitor orbit
U = pot.potential(stars_w[idx][:,:3]) #<-- units??
K = 0.5 * np.sum(stars_w[idx][:,3:]**2, axis=1) #<-- units km^2 s^-2

Uprog = pot.potential(prog_w[:3])
Kprog = 0.5 * np.sum(prog_w[3:]**2)
# %%
fig, ax = plt.subplots()
ax.scatter(ssc_table['phi1'], U-Uprog+K-Kprog, c='k', s=1)
# %%
# QUICK HACK of tse.gen_perturbed_stream: same create_stream call, but
#   - Nstars chosen so pairs are released every 2/release_per_myr Myr (default 2 particles / Myr)
#   - snapshots every dt_snap_myr Myr (exact lookback times, today is the last one), returned
#     instead of thrown away. unreleased particles are NaN in a snapshot.
# memory: n_snap x Nstars x 6 x 8 bytes, x2 (create_stream also keeps the unperturbed snaps).
#   gd1 (2700 Myr, tdis 0.1 Gyr): ~5200 particles x 2700 snaps -> ~0.7 GB each. set snap_lookback_myr to cut it.
def gen_perturbed_stream_snaps(orbit, perturber_dict, release_per_myr=2., dt_snap_myr=1.,
                               snap_lookback_myr=None, mass_loss=True, tdis_gyr=0.1, seed=0,
                               verbose=True):
    pot_host = agama.Potential(repo_path+"/data/MWPotential2014.ini")
    apo, age, init_displacement, mprog = tse.o.retrieve_sim_info(orbit)   # age in Myr
    prog_w0 = np.array(init_displacement)
    prog_pot = agama.Potential(type='Plummer', mass=mprog, scaleRadius=4e-3)
    time_total = age / tse.timeUnitMyr

    # create_stream releases n_release pairs evenly over [time_begin, time_dis], spacing span/(n_release-1)
    span_myr = age - tdis_gyr*1e3
    n_release = int(round(span_myr * release_per_myr / 2.)) + 1
    Nstars = 2 * n_release
    if verbose:
        print('Nstars = %d (one pair every %.3f Myr)' % (Nstars, span_myr/(n_release-1)))

    # snapshot epochs: exact multiples of dt_snap_myr before today, increasing, today last
    # (create_stream takes xv_snaps[-1] as today, so the last one has to be time_end = time_total)
    max_lb = age if snap_lookback_myr is None else min(snap_lookback_myr, age)
    lookback_myr = np.arange(0., max_lb + 1e-9, dt_snap_myr)[::-1]
    snap_times = time_total - lookback_myr / tse.timeUnitMyr
    keep = snap_times >= 0.                       # time_begin is 0
    lookback_myr, snap_times = lookback_myr[keep], snap_times[keep]
    snap_times[-1] = time_total
    if verbose:
        print('%d snapshots, ~%.2f GB per snapshot array' % (len(snap_times), len(snap_times)*Nstars*6*8/1e9))

    (time_sat, time_sat_perturbed,
     orbit_sat, orbit_sat_perturbed,
     xv_stream, xv_stream_perturbed,
     time_perturber, orbit_perturber,
     ic_stream, pert_location_today, pert_location_flyby,
     xv_snaps, xv_snaps_perturbed) = tse.create_stream(
        create_ic_method=tse.create_ic_chen25, seed=seed,
        time_total=time_total, num_particles=Nstars,
        pot_host=pot_host, posvel_sat=prog_w0, mass_sat=mprog,
        update_prog_orbit=True,
        pot_sat=prog_pot, add_perturber=True, perturber_dict=perturber_dict,
        gen_unperturbed=True, xv_stream_input=None,
        n_snapshots=snap_times,                   # <-- the hack: an array of epochs
        return_flyby_location=True, verbose=verbose,
        tdis=tdis_gyr/tse.timeUnitGyr, mass_loss=mass_loss)

    return {'snap_times': snap_times, 'lookback_myr': lookback_myr,
            'xv_snaps': xv_snaps_perturbed,          # (n_snap, Nstars, 6) perturbed
            'xv_snaps_unpert': xv_snaps,              # (n_snap, Nstars, 6) unperturbed
            'time_prog': time_sat_perturbed, 'orbit_prog': orbit_sat_perturbed,   # perturbed prog orbit
            'time_prog_unpert': time_sat, 'orbit_prog_unpert': orbit_sat,
            'time_perturber': time_perturber, 'orbit_perturber': orbit_perturber,
            't_flyby': time_total - perturber_dict['t_impact'],
            'stars_w': xv_stream_perturbed, 'prog_w': prog_w0.copy(),
            'pot_host': pot_host}


def prog_at(times, time_prog, orbit_prog):
    """progenitor 6d at arbitrary times, linear interp on create_stream's orbit grid (~1 Myr spacing)."""
    return np.column_stack([np.interp(times, time_prog, orbit_prog[:, j]) for j in range(6)])


def energy(pot, xv):
    """E = v^2/2 + Phi(x) in km^2/s^2 (agama units kpc, km/s, Msun)."""
    xv = np.atleast_2d(xv)
    return 0.5*np.sum(xv[:, 3:]**2, axis=1) + pot.potential(xv[:, :3])


def dE_phi1_snapshot(xv, prog_xv, pot):
    """
    energy offset from the progenitor (host potential only -- static, so a star's E is conserved
    after release except for the perturber kick) vs. phi1 in jake's galactocentric frame centred
    on the progenitor AT THAT SNAPSHOT. NaN (unreleased) particles dropped.
    returns phi1 [deg], dE [km^2/s^2], index of the kept particles.
    """
    ok = np.flatnonzero(np.isfinite(xv).all(axis=1))
    _, coords = tse.get_streamcoords(None, xv[ok], prog_w=prog_xv)
    dE = energy(pot, xv[ok]) - energy(pot, prog_xv)[0]
    return np.asarray(coords['phi1']), dE, ok


# %%
# generate. pass snap_lookback_myr=500 or so to keep memory down if you only care about after the impact.
snaps = gen_perturbed_stream_snaps(orbit, perturber_dict, release_per_myr=2., dt_snap_myr=1.,
                                   snap_lookback_myr=None, mass_loss=True, tdis_gyr=0.1, seed=0)


# %%
# loop: dE vs phi1 at every snapshot (perturbed in colour by release order, unperturbed in grey)
plot_every = 2                       # e.g. 10 to plot every 10 Myr
outdir_frames = repo_path + '/mov/impact_energetics/'
os.makedirs(outdir_frames, exist_ok=True)

pot_host = snaps['pot_host']
snap_times, lookback_myr = snaps['snap_times'], snaps['lookback_myr']
prog_xv_all  = prog_at(snap_times, snaps['time_prog'], snaps['orbit_prog'])
prog_xv_all0 = prog_at(snap_times, snaps['time_prog_unpert'], snaps['orbit_prog_unpert'])
t_flyby_lb_myr = (snap_times[-1] - snaps['t_flyby']) * tse.timeUnitMyr
Nstars_tot = snaps['xv_snaps'].shape[1]

# fixed axes so the frames make a movie: set from today's stream
phi1_today, dE_today, _ = dE_phi1_snapshot(snaps['xv_snaps'][-1], prog_xv_all[-1], pot_host)
xlim = np.nanpercentile(phi1_today, [0.5, 99.5]) + np.array([-5, 5])
ylim = np.nanpercentile(dE_today, [0.5, 99.5]) * 1.2

for f_i in glob.glob(outdir_frames + 'frame_*.png'):   # clear old frames so a rerun can't mix sets
    os.remove(f_i)
n_frame = 0                          # consecutive frame number (ffmpeg's %05d stops at the first gap)
for k in tqdm(range(0, len(snap_times), plot_every)):
    xv, xv0 = snaps['xv_snaps'][k], snaps['xv_snaps_unpert'][k]
    if not np.isfinite(xv).all(axis=1).any():
        continue                     # nothing released yet
    phi1, dE, ok = dE_phi1_snapshot(xv, prog_xv_all[k], pot_host)
    phi1_0, dE_0, _ = dE_phi1_snapshot(xv0, prog_xv_all0[k], pot_host)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(phi1_0, dE_0, s=1, c='0.75', rasterized=True, label='unperturbed')
    sc = ax.scatter(phi1, dE, s=1, c=ok, cmap='viridis', vmin=0, vmax=Nstars_tot,
                    rasterized=True, label='perturbed')
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xlim(xlim); ax.set_ylim(ylim)
    ax.set_xlabel(r'$\phi_1$ [deg] (galactocentric, prog-centred)')
    ax.set_ylabel(r'$E - E_{\rm prog}$ [km$^2$ s$^{-2}$]')
    when = 'before' if lookback_myr[k] > t_flyby_lb_myr else 'after'
    ax.set_title('%.0f Myr ago  (impact %.0f Myr ago; %s)' % (lookback_myr[k], t_flyby_lb_myr, when))
    fig.colorbar(sc, ax=ax, label='particle index (release order)')
    ax.legend(loc='upper right', markerscale=5, fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir_frames + 'frame_%05d.png' % n_frame, dpi=100)   # fixed 800x400 px: even, same every frame
    plt.close(fig)
    n_frame += 1

# movie (from the frames dir):
# ffmpeg -framerate 30 -i frame_%05d.png -vf "scale=trunc(iw/2)*2:trunc(ih/2)*2" -pix_fmt yuv420p energy_wiggles.mp4

# %%
