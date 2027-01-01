"""Helpers for light-curve and radial-velocity fits and their plots.

Orbital geometry (``t14``, ``b_to_inc``, ``inc_to_b``, ``rho_to_ar``), phase
curves (``cowan_agol``, ``phase_curve_quantities``), time binning (``lcbin``,
from pycheops; ``bin_data`` from juliet), phases (``get_phases``, from juliet),
noise (``pipe_mad``, ``p2p_sigma``, ``red_noise_beta``, ``fake_allan_deviation``)
and corner plots.

Ported from jstark ``jstark/fitting/utils.py``, ``p2p_sigma`` from
``jstark/extraction/metrics.py`` and ``red_noise_beta`` from
``jstark/fitting/fit.py`` (commit 4b13bd2).
"""
import numpy as np
import matplotlib.pyplot as plt
import astropy.constants as con
from astropy.stats import mad_std

__all__ = ['t14', 'b_to_inc', 'inc_to_b', 'rho_to_ar', 'cowan_agol', 'phase_curve_quantities',
           'curve_quantities', 'phase_grid',
           'pipe_mad', 'lcbin', 'rms', 'fake_allan_deviation', 'corner_plot', 'p2p_sigma',
           'red_noise_beta', 'get_quantiles', 'quantile_band', 'get_phases', 'bin_data']

# robust standard deviation from the median absolute deviation (normal distribution)
MAD_TO_SIGMA = 1.482602218505602


def t14(per, ar, rprs, b, ecc=0, omega=90, transit=True):
    """
    To compute transit/eclipse duration from Period, a/R*, Rp/R*, b, eccentricity, and omega

    Parameters:
    -----------
    per : float, or numpy.ndarray
        Orbital period (in days) of the planet
    aR : float, or numpy.ndarray
        Scaled semi-major axis, a/R*
    rprs : float, or numpy.ndarray
        Planet-to-star radius ratio, Rp/R*
    bb : float, or numpy.ndarray
        Impact parameter
    ecc: float, or numpy.ndarray
        Eccentricity of the orbit
    omega: float, or numpy.ndarray
        Argument of periastron (deg)
    transit: bool
        Whether to compute transit or occultation duration

    Returns
    -------
    t14 : float, or numpy.ndarray
        Transit/occultation duration, in days
    """

    inc_rad = np.radians( b_to_inc(b=b, ar=ar, ecc=ecc, omega=omega) )
    omega = np.radians(omega)

    # Computing inclination from impact parameter
    term1 = np.sqrt( (1 + rprs)**2 -  b**2  )
    t14 = ( per / np.pi ) * np.arcsin( term1 / ar / np.sin( inc_rad ) )

    # Factor accounting for eccentric orbit
    if transit:
        fac = np.sqrt( 1 - ecc**2 ) / ( 1 + (ecc*np.sin(omega)) )
    else:
        fac = np.sqrt( 1 - ecc**2 ) / ( 1 - (ecc*np.sin(omega)) )
    
    return t14 * fac

def b_to_inc(b, ar, ecc=0., omega=90., transit=True):
    """Computing inclination from impact parameter"""
    # First converting all angles to radians
    omega = np.radians(omega)
    if transit:
        cosi = b * ( 1 + ( ecc * np.sin(omega) ) ) / ar / (1 - ecc**2)
    else:
        cosi = b * ( 1 - ( ecc * np.sin(omega) ) ) / ar / (1 - ecc**2)
    return np.rad2deg( np.arccos( cosi ) )

def inc_to_b(inc, ar, ecc=0., omega=90., transit=True):
    """To compute impact parameter from inclination"""
    # First convert all angles to radians
    inc, omega = np.radians(inc), np.radians(omega)
    if transit:
        bb = ar * np.cos(inc) * (1 - ecc**2) / ( 1 + ( ecc * np.sin(omega) ) )
    else:
        bb = ar * np.cos(inc) * (1 - ecc**2) / ( 1 - ( ecc * np.sin(omega) ) )
    return bb

def rho_to_ar(rho, per):
    """To compute a/R* from rho"""
    G = con.G.value
    a = ((rho * G * ((per * 24. * 3600.)**2)) / (3. * np.pi))**(1. / 3.)
    return a

def cowan_agol(omega_t, fp, C1, D1, C2=0., D2=0.):
    """Planet flux of juliet's Cowan & Agol (2008) phase curve (relative to the star).

    ``omega_t = 2 pi (t - t_secondary) / P`` (0 at the eclipse, pi at the
    transit)::

        F = fp + C1 (cos wt - 1) + D1 sin wt + C2 (cos 2wt - 1) + D2 sin 2wt

    so ``fp`` is the planet flux at the eclipse (the eclipse depth). Inputs
    broadcast (e.g. ``omega_t[:, None]`` against posterior samples).
    """
    w = np.asarray(omega_t, float)
    return (fp + C1 * (np.cos(w) - 1.) + D1 * np.sin(w)
            + C2 * (np.cos(2. * w) - 1.) + D2 * np.sin(2. * w))


def phase_curve_quantities(fp, C1, D1, C2=0., D2=0., ngrid=1440):
    """Derived quantities of a Cowan & Agol phase curve, per posterior sample.

    Returns a dict of arrays (relative flux, degrees):

    * ``fday``: planet flux at the eclipse (``fp``);
    * ``fnight``: planet flux at the transit (``fp - 2 C1``);
    * ``fmax``, ``fmin``: maximum and minimum over the orbit;
    * ``amp``: peak-to-peak amplitude ``fmax - fmin``;
    * ``offset``: phase of the maximum *before* the eclipse, in degrees
      (positive = peak before the eclipse = hot spot east of the
      substellar point), in (-180, 180];
    * ``offset_min``: phase of the minimum before the transit, same
      convention.
    """
    fp, C1, D1, C2, D2 = (np.atleast_1d(np.asarray(x, float)) for x in (fp, C1, D1, C2, D2))
    w = 2. * np.pi * phase_grid(ngrid)
    F = cowan_agol(w[:, None], fp[None], C1[None], D1[None], C2[None], D2[None])
    out = curve_quantities(F)
    out.update(fday=fp + 0. * C1, fnight=fp - 2. * C1)
    return out


def phase_grid(ngrid=1440):
    """Orbital phases from the eclipse, ``-0.5`` (transit) to ``0.5`` (excluded), with 0 (the
    eclipse) at index ``ngrid // 2`` (``ngrid`` even)."""
    return np.arange(ngrid) / ngrid - 0.5


def curve_quantities(F):
    """Quantities of phase curves ``F`` (``(ngrid, nsamples)``, relative flux) on
    :func:`phase_grid`: ``fday`` (at the eclipse), ``fnight`` (at the transit), ``fmax``,
    ``fmin``, ``amp`` (``fmax - fmin``), ``offset`` (degrees of phase of the maximum
    *before* the eclipse: positive = hot spot or bright region east of the substellar
    point) and ``offset_min`` (of the minimum before the transit), with the extrema
    refined by a parabola through the grid neighbours."""
    F = np.asarray(F, float)
    ngrid = F.shape[0]
    w = 2. * np.pi * phase_grid(ngrid)
    imax, imin = np.argmax(F, axis=0), np.argmin(F, axis=0)
    cols = np.arange(F.shape[1])

    def refine(i):
        im, ip = (i - 1) % ngrid, (i + 1) % ngrid
        y0, y1, y2 = F[im, cols], F[i, cols], F[ip, cols]
        den = y0 - 2. * y1 + y2
        d = np.where(den != 0, 0.5 * (y0 - y2) / np.where(den != 0, den, 1.), 0.)
        return w[i] + d * (w[1] - w[0]), y1 - 0.25 * (y0 - y2) * d

    wmax, fmax = refine(imax)
    wmin, fmin = refine(imin)
    wrap = lambda a: (np.degrees(a) + 180.) % 360. - 180.
    off = -wrap(wmax)
    off_min = -wrap(wmin - np.pi)
    off = np.where(off <= -180., off + 360., off)
    off_min = np.where(off_min <= -180., off_min + 360., off_min)
    return dict(fday=F[ngrid // 2], fnight=F[0], fmax=fmax, fmin=fmin, amp=fmax - fmin,
                offset=off, offset_min=off_min)


def pipe_mad(x, axis=0):
    return np.nanmedian(np.abs(np.diff(x, axis=axis)), axis=axis)

def lcbin(time, flux, binwidth=0.06859, nmin=4, time0=None,
        robust=False, tmid=False):
    """
    ------ A function from pycheops -------
    Calculate average flux and error in time bins of equal width.
    The default bin width is equivalent to one CHEOPS orbit in units of days.
    To avoid binning data on either side of the gaps in the light curve due to
    the CHEOPS orbit, the algorithm searches for the largest gap in the data
    shorter than binwidth and places the bin edges so that they fall at the
    centre of this gap. This behaviour can be avoided by setting a value for
    the parameter time0.
    The time values for the output bins can be either the average time value
    of the input points or, if tmid is True, the centre of the time bin.
    If robust is True, the output bin values are the median of the flux values
    of the bin and the standard error is estimated from their mean absolute
    deviation. Otherwise, the mean and standard deviation are used.
    The output values are as follows.
    * t_bin - average time of binned data points or centre of time bin.
    * f_bin - mean or median of the input flux values.
    * e_bin - standard error of flux points in the bin.
    * n_bin - number of flux points in the bin.
    :param time: time
    :param flux: flux (or other quantity to be time-binned)
    :param binwidth:  bin width in the same units as time
    :param nmin: minimum number of points for output bins
    :param time0: time value at the lower edge of one bin
    :param robust: use median and robust estimate of standard deviation
    :param tmid: return centre of time bins instead of mean time value
    :returns: t_bin, f_bin, e_bin, n_bin
    """
    if time0 is None:
        tgap = (time[1:]+time[:-1])/2
        gap = time[1:]-time[:-1]
        j = gap < binwidth
        gap = gap[j]
        tgap = tgap[j]
        time0 = tgap[np.argmax(gap)]
        time0 = time0 - binwidth*np.ceil((time0-min(time))/binwidth)

    n = int(1+np.ceil(np.ptp(time)/binwidth))
    r = (time0,time0+n*binwidth)
    n_in_bin,bin_edges = np.histogram(time,bins=n,range=r)
    bin_indices = np.digitize(time,bin_edges)

    t_bin = np.zeros(n)
    f_bin = np.zeros(n)
    e_bin = np.zeros(n)
    n_bin = np.zeros(n, dtype=int)

    for i,n in enumerate(n_in_bin):
        if n >= nmin:
            j = bin_indices == i+1
            n_bin[i] = n
            if tmid:
                t_bin[i] = (bin_edges[i]+bin_edges[i+1])/2
            else:
                t_bin[i] = np.nanmean(time[j])
            if robust:
                f_bin[i] = np.nanmedian(flux[j])
                e_bin[i] = 1.25*np.nanmean(abs(flux[j] - f_bin[i]))/np.sqrt(n)
            else:
                f_bin[i] = np.nanmean(flux[j])
                # one point: no scatter to estimate (pycheops divides 0 by 0 here)
                e_bin[i] = np.std(flux[j])/np.sqrt(n-1) if n > 1 else np.nan

    j = (n_bin >= nmin)
    return t_bin[j], f_bin[j], e_bin[j], n_bin[j]

def rms(x):
    return np.sqrt( np.nanmean( (x - np.nanmean(x))**2 ) )

def fake_allan_deviation(times, residuals, binmax=10, method='pipe', timeunit=None, plot=True):
    """Estimate and optionally plot a noise-vs-bin-size curve (a proxy for Allan deviation).

    The function computes the scatter of binned residuals for a sequence
    of integer bin sizes and returns both the computed noise (in ppm) and
    a white-noise expectation for comparison. When ``plot=True`` a
    log-log figure is produced with a secondary x-axis that maps bin size
    to a time-unit (days/hours/minutes) according to the total span of
    ``times``.

    Parameters
    ----------
    times : array-like
        Time stamps of the observations (assumed in days).
    residuals : array-like
        Residual fluxes (same length as ``times``).
    binmax : int, optional
        Parameter controlling the maximum number of bins. The function
        will evaluate binsizes from 1..int(len(times)/binmax). Default 10.
    method : {'pipe', 'std', 'rms', 'astropy'}, optional
        Method used to estimate the scatter of the binned residuals:
        - 'pipe' : use ``pipe_mad`` (median absolute differences estimator)
        - 'std'  : use ``np.nanstd``
        - 'rms'  : use the root-mean-square (``rms`` helper)
        - 'astropy' : use ``astropy.stats.mad_std`` (robust MAD-based std)
    timeunit : {'d', 'hr', 'min'}, optional
        If provided, forces the time unit used in the secondary x-axis
        to days ('d'), hours ('hr'), or minutes ('min'). By default the
        function selects the most appropriate unit based on the total
        span of ``times``.
    plot : bool, optional
        If ``True`` (default), create and display a matplotlib figure with
        the computed noise curve and the white-noise expectation.

    Returns
    -------
    fig : matplotlib.figure.Figure or None
        The created figure if ``plot=True``, otherwise ``None``.
    axs : matplotlib.axes.Axes or None
        The axes object for the figure if ``plot=True``, otherwise ``None``.
    binsize : ndarray
        Integer array of evaluated bin sizes.
    noise_ppm : ndarray
        Computed scatter of binned residuals converted to parts-per-million
        (ppm), corresponding to ``binsize``.
    white_noise_expec : ndarray
        White-noise expectation (ppm) computed as
        ``noise_func(residuals) / sqrt(binsize)`` (with a small-sample
        correction applied). Values for ``binsize==0`` will be ``inf`` or
        undefined.
    """

    # Computing bin-size
    binsize = np.arange(1, int(len(times)/binmax), 1)
    # Array to save noise
    noise = np.zeros( len(binsize) )
    # Number of data points in each bin
    nbin = np.zeros( len(binsize) )

    # Choosing the method to compute noise
    if method == 'pipe':
        noise_func = pipe_mad
    elif method == 'std':
        noise_func = np.nanstd
    elif method == 'rms':
        noise_func = rms
    elif method == 'astropy':
        noise_func = lambda x: mad_std(x, ignore_nan=True)
    else:
        raise ValueError("Method should be one of 'pipe', 'std', 'rms', or 'astropy'.")

    # Computing binning for each binsize, and then computing the stddev of the binned residuals
    for i in range(len(binsize)):
        if binsize[i] != 1:
            _, binned_flux, _, _ = lcbin(time=times, flux=residuals, nmin=1, binwidth=binsize[i] * np.nanmedian(np.diff(times)) )
        else:
            binned_flux= np.copy( residuals )
    
        noise[i] = noise_func(binned_flux)
        nbin[i] = int( np.floor( len(residuals) / binsize[i] ) )

    # Converting binsize to time units
    time_binsize = binsize * np.nanmedian( np.diff(times) )

    # First, let's estimate the time units we need from times array:
    if timeunit is None:
        if np.ptp(time_binsize) >= 1.:
            ## If times duration is greater than 2 hours, we use days
            time_unit_multiplication_factor = 1.     # Units are already in days
            time_unit_label = 'Time period [d]'
        elif ( np.ptp(time_binsize) > 5/24 ) and ( np.ptp(time_binsize) < 1. ):
            ## If times duration is greater than 2 hours, but less than 2 days, we use hours
            time_unit_multiplication_factor = 24.    # Converting days to hours
            time_unit_label = 'Time period [hr]'
        else:
            ## If times duration is less than 2 hours, we use minutes
            time_unit_multiplication_factor = 24 * 60
            time_unit_label = 'Time period [min]'
    else:
        if timeunit == 'd':
            time_unit_multiplication_factor = 1.
            time_unit_label = 'Time period [d]'
        elif timeunit == 'hr':
            time_unit_multiplication_factor = 24.
            time_unit_label = 'Time period [hr]'
        elif timeunit == 'min':
            time_unit_multiplication_factor = 24 * 60
            time_unit_label = 'Time period [min]'
        else:
            raise ValueError("timeunit should be one of 'd', 'hr', or 'min'.")
    
    # The following two functions will convert binsize to time (in minutes) and vice versa
    def bin2time(binsize):
        return binsize * np.nanmedian(np.diff(times)) * time_unit_multiplication_factor

    def time2bin(bintime):
        return bintime / ( np.nanmedian(np.diff(times)) * time_unit_multiplication_factor )
    
    # Computing the white-noise expectation
    white_noise_expec = noise_func(residuals)/np.sqrt(binsize) * 1e6 * np.sqrt(nbin / (nbin - 1.))
    
    if plot:
        # ----------------------------------
        #  And generating the plot
        # ----------------------------------
        fig, axs = plt.subplots()
        
        ## First plotting the computed noise
        axs.plot(binsize, noise * 1e6, color='dodgerblue', lw=1., label='Computed noise', zorder=10)
        ## Now plotting the white-noise expectation
        axs.plot(binsize, white_noise_expec, color='orangered', label='White-noise expectation')

        ## Adding secondary x-axis for time
        secax = axs.secondary_xaxis('top', functions=(bin2time, time2bin))
        secax.set_xlabel(time_unit_label, labelpad=10)

        axs.set_xscale('log')
        axs.set_yscale('log')

        axs.set_xlabel('Bin size [Number of points]')
        axs.set_ylabel('Noise estimate [ppm]')

        axs.legend()
    else:
        fig, axs = None, None

    return fig, axs, binsize, noise*1e6, white_noise_expec


def corner_plot(samples, labels, **kwargs):
    """Generate a corner plot from MCMC samples.

    Parameters
    ----------
    samples : ndarray
        2D array of shape (n_samples, n_parameters) containing the MCMC samples.
    labels : list of str
        List of parameter names for labeling the axes.
    figsize : tuple, optional
        Size of the figure to create. Default is (9, 9).

    Returns
    -------
    fig : matplotlib.figure.Figure
        The generated corner plot figure.
    """

    import corner
    samples = np.transpose( np.vstack( samples ) )

    fig = corner.corner(samples, labels=labels,
                        show_titles=True, title_fmt=".2f",
                        quantiles=[0.16,0.5,0.84], **kwargs)

    return fig


def p2p_sigma(y, axis=-1):
    """Robust point-to-point standard deviation of ``y`` (white-noise equivalent).

    ``1.4826 * median(|d - median(d)|) / sqrt(2)`` with ``d`` the consecutive
    differences.
    """
    d = np.diff(np.asarray(y, float), axis=axis)
    med = np.nanmedian(d, axis=axis, keepdims=True)
    return MAD_TO_SIGMA * np.nanmedian(np.abs(d - med), axis=axis) / np.sqrt(2.)


def red_noise_beta(resid, bins=(8, 16, 32, 64, 128)):
    """Red-noise factor beta: rms of non-overlapping bin means over the white-noise expectation."""
    r = np.asarray(resid, float)
    r = r[np.isfinite(r)]
    s1 = np.std(r)
    out = []
    for n in bins:
        m = r.size // n
        if m < 8:
            out.append(np.nan)
            continue
        rb = r[:m * n].reshape(m, n).mean(axis=1)
        out.append(np.std(rb) / (s1 / np.sqrt(n) * np.sqrt(m / (m - 1.))))
    return np.asarray(bins), np.asarray(out)


def get_quantiles(dist, alpha=0.68):
    """Median and the bounds of the ``alpha`` credible interval around it, from order
    statistics: ``(median, upper, lower)``.

    Ported from ``juliet.utils.get_quantiles`` (juliet 2.2.11, MIT licence, copyright
    Nestor Espinoza), so that ``posteriors.txt`` and ``evaluate(return_err=True)``
    give juliet's numbers for the same draws (juliet before 2.2.11: one place too high in
    the ordered draws when their number is even). Needs a few draws more than
    ``1 / (1 - alpha)`` (IndexError otherwise).
    """
    dist = np.asarray(dist)
    ordered = dist[np.argsort(dist)]
    n = len(dist)
    side = int(n * (alpha / 2.) + 1)
    if n % 2 == 0:
        up = int(n / 2.)
        down = up - 1
        return (ordered[up] + ordered[down]) / 2., ordered[up + side], ordered[down - side]
    mid = int(n / 2.)
    return ordered[mid], ordered[mid + side], ordered[mid - side]


def quantile_band(samples, alpha=0.68):
    """:func:`get_quantiles` of every column of ``(ndraws, npoints)`` model samples:
    ``(median, upper, lower)`` arrays."""
    s = np.asarray(samples, float)
    o = np.sort(s, axis=0)
    n = s.shape[0]
    side = int(n * (alpha / 2.) + 1)
    if n % 2 == 0:
        up = int(n / 2.)
        down = up - 1
        return 0.5 * (o[up] + o[down]), o[up + side], o[down - side]
    mid = int(n / 2.)
    return o[mid], o[mid + side], o[mid - side]


def get_phases(t, P, t0, phmin=0.5):
    """Orbital phases of the times ``t`` for period ``P`` and transit time ``t0`` (their
    medians if arrays), in ``[phmin - 1, phmin)``; juliet's ``utils.get_phases``."""
    P, t0 = np.median(P), np.median(t0)
    if np.ndim(t) == 0:
        phase = ((float(t) - t0) / P) % 1
        return phase - 1. if phase >= 0.5 else phase
    phase = ((np.asarray(t, float) - t0) / P) % 1
    phase[phase >= phmin] -= 1.
    return phase


def bin_data(x, y, n_bin, yerr=None, method='median'):
    """Bins of ``n_bin`` consecutive points: ``(x, y, error)`` (juliet's ``utils.bin_data``,
    2.2.11; older versions left out the last point of each bin). Without ``yerr`` the error is the
    standard deviation over sqrt(n); with it, sqrt(sum yerr^2) / n. ``n_bin`` below 2 is
    taken as 2 (juliet fails with 0 and averages nothing with 1); no points give empty
    arrays."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.size == 0:
        return np.array([]), np.array([]), np.array([])
    n_bin = max(2, int(n_bin))
    if method not in ('median', 'mean'):
        raise ValueError(f'method {method!r}: "mean" or "median".')
    avg = np.median if method == 'median' else np.mean
    xb, yb, eb = [], [], []
    for i in range(0, len(x), n_bin):
        s = slice(i, i + n_bin)
        xb.append(avg(x[s]))
        yb.append(avg(y[s]))
        if yerr is None:
            eb.append(np.sqrt(np.var(y[s])) / np.sqrt(len(y[s])))
        else:
            e = np.asarray(yerr, float)[s]
            eb.append(np.sqrt(np.sum(e ** 2)) / float(len(e)))
    return np.array(xb), np.array(yb), np.array(eb)
