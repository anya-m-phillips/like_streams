# i `like_streams`.

Here we'll compare perturbed particle spray streams to a "1/x" filter shape, mimicking the characteristic impact shape from, e.g., Yoon+2011, where the kick toward the impact site is given by

$$
\Delta v_x = -\frac{2 G M_{\rm sub}v_{\perp}^2 x}{v_{\rm enc}b^2(v_{\perp}^2(x/b)^2 + v_{\rm enc}^2)}\\
 \\
= -\frac{2 G M_{\rm sub}}{v_{\rm enc}} \frac{x}{x^2 + (\frac{b v_{\rm enc}}{v_{\perp}})^2}
$$

We'll model the shapes of signals then as 

$$
y = \frac{ax}{x^2 + w^2},
$$

where $a = -\frac{2 G M_{\rm sub}}{v_{\rm enc}}$ and $w=\frac{b v_{\rm enc}}{v_{\perp}}$. The extrema of this expression are located at $\pm w$ (the "width" of the signal) and have values $A=\pm a/2w$ (intuitively this makes sense, by making $w$ larger we're decreasing the perpendicular relative to the total encounter velocity, both broadening the perturbation and reducing amplitude). We can also write

$$
y = \frac{(2wA)(x-l)}{(x-l)^2 + w^2} = A\left[\frac{2w(x-l)}{(x-l)^2 + w^2}\right]
$$

where now $A$ is the actual amplitude of the signal, and $l$ is its offset from zero so that the extrema are at $l\pm w$.

If the stream has a tilt and is not centered exactly at $y=0$ it becomes convenient to add a linear term, so that

$$
y = A\left[\frac{2w(x-l)}{(x-l)^2 + w^2}\right] + [m(x-l)+b].
$$

The model is linear in $A, m, b$ and nonlinear in $w, l$. 

![example_filter.png](figures/example_filter.png)

We'll use a Gaussian likelihood to optimize for the best parameters, requiring that in each phase space dimension we add the intrinsic stream width parameter $\sigma_{\rm stream}$. 

With some linear algebra (documentation in progress at `filter_memo/`; currently .gitignore-ed), we can show that for any given $(w, l, \sigma_{\rm stream})$ there exists a closed form expression for the highest-likelihood $A, m, b$ since the model is linear in those parameters (this speeds up the optimization considerably, along with the fact that a subset of the Fisher information matrix is independent of $w$ and need not be re-computed at every grid point). 


# important scripts

## `paths.py`:

automatically determine the local system and assign paths to things correctly 

## `tsetse.py`: 

generating perturbed streams. todo document in an additional .md


## `inputs.py`:

formatting inputs to filter from particle spray simulations. options to paint on Via and Gaia-like noise. 

1. inputs_agama : for a type of stream simulation I generated many of at one point. mostly ignored now. 

2. inputs_galactocentric : good as long as you have xv for the stream and (optionally) the progenitor for straightenig purposes. various utilities for changing between galactocentric, known stream frames, fitting great circle streamframes. `stream_frame` picks the frame: `'great_circle'` (fit to the stars, as seen from Earth), `'galactocentric'` (Jake's frame, aligned with the progenitor), or any astropy stream frame. `m_pop` sets the mass of the painted stellar population.


todo add functionality to ingest gaia membership catalogs. 

## `filter.py`:

matched filtering of streams with the 1/x + line model above, run separately in each phase-space dimension (`GRID_KEYS`: `phi2`, `pm_phi1`, `pm_phi2`, `v_gsr`). the maths will go in a memo; this is just the layout, in the order you'd call things.

1. `make_grid_dict(ssc)` the search grid: locations `l`, widths `w` (25 pc to 1 kpc at the stream's mean distance, log- or linearly spaced), and intrinsic widths `sig_<key>` per dimension.
2. `gridsearch(grid_dict, ssc, keys=None)` the best $A, m, b$ and the likelihoods at every $(l, w, \sigma_{\rm stream})$, in closed form. `keys` searches a subset of the dimensions (e.g. no `v_gsr`); it's stored as `res['keys']` and everything downstream follows it. `uncertainties=True` uses the noised columns and per-star errors, keeping only stars that pass `obs_limit`.
3. `marginal_A` the posterior on $A$ at each $l$ with $w$ and $\sigma_{\rm stream}$ marginalised out, and the detection statistic $z(l)$. `profile_best`, `marginal_quantiles` (e.g. $p(w\mid l)$) and `mixture_pdf` for the rest.
4. peaks in $|z|$, and flags for suspicious ones:
    - `find_z_peaks` local maxima of $|z|$ above `z_thresh`.
    - `ghost_flags` flags "ghosts": echoes of a stronger, opposite-sign wiggle nearby, recognisable because $p(w\mid l)$ piles up at the largest $w$.
    - `rank_smooth_peaks` ranks peaks by $|z|$ and counts how many steps in $l$ $z$ keeps falling on each side (`monotone_run`); `smooth` means at least `k` steps both ways. its peaks are in $|z|$ order, not the $l$ order of `find_z_peaks`.
5. `plot_detections` the diagnostic figure, one row per dimension: the stream, $z(l)$, and the fitted wiggle at each peak. `keys` and `keep_peaks` pick which rows and peaks to draw.

also: `generic_signal` (the model), `PRECISION_REQUIREMENTS_DICT` (the precision cuts), `nll_model_full`/`fit_baseline` (brute-force likelihood, for checking the closed form).


## `functions.py`: 

utilities. 

## `streamframe.py`:

galactocentric streamframe; credit Jake Nibauer. 





# additional notes

on cannon -- use the `agama` environment. on my own machine use the `ss-arm` environment 

