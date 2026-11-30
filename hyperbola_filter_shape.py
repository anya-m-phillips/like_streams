#   attempting a filter shape that is not 
#   physically motivated but can be multi-valued 
#   for when the spurs from an impact overlap 
#   vertically. 
#   motivation being that otherwise the overlapping 
#   spurs drag down the measured amplitude. 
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
# generating data for a multi-valued function
### this like basically doesn't generate data that looks like an impact. 
def generate_hyperbola_data_physical(a1, b2, k, s_range, n=200, seed=0,
                                      noise_std_along=0.1, noise_std_perp=0.1):
    """
    Physical generative model, fully multi-valued:
      1. Points start on the line y = a1*x, indexed by signed arc-length s.
      2. Noise added in the line's own (along, perp) frame BEFORE the
         curve-forming transform: s -> s + eps_along.
      3. For each noisy s, BOTH solutions p1(s), p2(s) of the perpendicular
         cross-section quadratic are kept -- this is the genuine two-valued
         mapping onto the hyperbola (no branch selection).
      4. eps_perp is added AFTER the push, as leftover scatter around the curve.
    """
    rng = np.random.default_rng(seed)
    theta = np.arctan(a1)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    norm1 = np.hypot(1.0, a1)

    s = np.linspace(s_range[0], s_range[1], n)
    eps_along = rng.normal(0, noise_std_along, size=s.shape)
    s_eff = s + eps_along

    V0  = s_eff * (cos_t - b2 * sin_t)
    c_p = sin_t + b2 * cos_t
    A_p = -c_p * norm1
    B_p = norm1 * V0
    C_p = -k

    disc = B_p**2 - 4 * A_p * C_p
    valid = disc >= 0
    s_eff, B_p, disc = s_eff[valid], B_p[valid], disc[valid]
    sqrt_disc = np.sqrt(disc)

    p_branches = [(-B_p + sqrt_disc) / (2 * A_p),
                  (-B_p - sqrt_disc) / (2 * A_p)]

    xs_clean, ys_clean, xs_noisy, ys_noisy = [], [], [], []
    for p_curve in p_branches:
        eps_perp = rng.normal(0, noise_std_perp, size=p_curve.shape)
        p_noisy = p_curve + eps_perp

        xs_clean.append(s_eff * cos_t - p_curve * sin_t)
        ys_clean.append(s_eff * sin_t + p_curve * cos_t)
        xs_noisy.append(s_eff * cos_t - p_noisy * sin_t)
        ys_noisy.append(s_eff * sin_t + p_noisy * cos_t)

    x_clean = np.concatenate(xs_clean)
    y_clean = np.concatenate(ys_clean)
    x_noisy = np.concatenate(xs_noisy)
    y_noisy = np.concatenate(ys_noisy)

    return x_clean, y_clean, x_noisy, y_noisy

# example: y = 0.5x asymptote, vertical asymptote (b2=0), k = 3 -- 1/x-style
x, y, x_noisey, y_noisey = generate_hyperbola_data_physical(
    a1=0.0, b2=.01, k=.1,
    # x_range=(-10, 10), y_range=(-3, 3),
    s_range=[-.1,.1],
    n=10000, 
    noise_std_along=0.01, 
    noise_std_perp=0.3)

# # example: y = 0.5x and y = 2x (b2=0.5), k = 3 -- general two-slope hyperbola
# x2, y2, x2_noisey, y2_noisey = ge_noiseynerate_hyperbola_data(a1=0.5, b2=0.5, k=3,
#                                   x_range=(-10, 10), y_range=(-10, 10),
#                                   n=200, noise_std=0.15)

fig, ax = plt.subplots()
# ax.scatter(x, y)
ax.scatter(x_noisey, y_noisey, c='k', s=.1)
# ax.set_aspect('equal')
# ax.set_xlim(-10,10)


# %%
# goodness of fit metric in x,y
def F(x, y, a1, b2, k):
    return (y-a1*x)*(x-b2*y) - k

def F_grad(x, y, a1, b2):
    """Partial derivatives of F wrt x and y (for Sampson distance)."""
    u = y - a1 * x      # first factor
    v = x - b2 * y      # second factor
    Fx = -a1 * v + u          # d/dx[(y-a1x)(x-b2y)]
    Fy = v - b2 * u           # d/dy[(y-a1x)(x-b2y)]
    return Fx, Fy

def sampson_distance(x, y, a1, b2, k, eps=1e-12):
    """
    Approximate geometric (orthogonal) distance from each (x,y) to the
    implicit curve F(x,y;a1,b2,k)=0, via the first-order Sampson approximation:
        d^2 ≈ F^2 / (Fx^2 + Fy^2)
    """
    f = F(x, y, a1, b2, k)
    Fx, Fy = F_grad(x, y, a1, b2)
    grad_sq = Fx**2 + Fy**2
    d2 = f**2 / (grad_sq + eps)
    return np.sqrt(d2)

def lnL(x, y, params, sigma): #<-- problem of like which direction is sigma going in..
    return -sampson_distance(x, y, params[0], params[1], params[2])**2 / (2*sigma**2)

x = np.linspace(-50,50,100)
y = x
XY = np.meshgrid(x, y)
Fs = sampson_distance(XY[0], XY[1], a1=0.0, b2=-0.3, k=80)# #F(XY[0], XY[1], a1=0, b2=0.5, k=2)
params = (0.0, -0.3, 80)
lnLs=lnL(XY[0], XY[1], params, sigma=.1)
#extrema
ma, mi = np.max(Fs), np.min(Fs)
edge = max([np.abs(ma), np.abs(mi)])
fig, ax = plt.subplots()
ob = ax.scatter(XY[0], XY[1], s=20, c=Fs, cmap='copper')#, vmin=0, vmax=50)
fig.colorbar(ob, label='sampson distance')


# %%
