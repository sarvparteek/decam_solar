"""!
@file sfu.py
@brief Correlate night-sky brightness with solar activity (F10.7, in sfu).

@details
Companion code to E. F. Schlafly, "DESI Survey Margin & Solar-induced Sky
Brightness" (internal DESI presentation, LLNL, 9 September 2021).

The module loads per-exposure sky measurements from one of three surveys,
puts them into a common "ccds" table modelled on the Legacy Surveys
survey-ccds files, matches each exposure to the Penticton 10.7 cm solar
radio flux, and fits the sky brightness (in linear flux units) with

@code
    sky = c0 + c1*(X - 1) + c2*(SFU - 70) + c3*d_pole
          + sum_k [a_k cos(k*w*mjd) + b_k sin(k*w*mjd)],   w = 2*pi/365.25
@endcode

where X is airmass, d_pole is the normalised angular distance from the
ecliptic pole (a zodiacal-light proxy) and the Fourier terms absorb annual
and semi-annual seasonal variations. Uncertainties come from bootstrap
resampling of whole 30-day blocks.

@par Common "ccds" format
All data sets are put into the column layout of the Legacy Surveys
survey-ccds files, documented at
https://www.legacysurvey.org/dr11/files/#survey-ccds-camera-dr11-fits-gz
(the DECam input here is the DR9 version of the same file). The columns used
by this module, with their survey-ccds definitions:
  - @c mjd_obs      (float64, MJD UTC) Observation date.
  - @c airmass      (float32) Airmass at telescope boresight.
  - @c ccdskycounts (float32, ADU/s) Mean sky level per pixel (for DECam,
                    approximately the median of the CP @c ooi image divided
                    by exptime).
  - @c ccdzpt       (float32, AB mag) CCD zero point: a source of this
                    magnitude gives 1 count/s.
  - @c skyrms       (float32, counts/s) Sky rms for the whole image.
  - @c filter       (str) Filter name (g, r, i, z for DECam).
  - @c ccd_cuts     (int64) Bitmask of CCD image quality; 0 = passes all
                    cuts (bits: https://www.legacysurvey.org/dr11/bitmasks/).
  - @c ra, @c dec   (float64, deg) Approximate CCD centre.
  - @c ccdname      (str) CCD name (e.g. N4); DECam only, used for selection.
.
For SDSS and BOSS the loaders reproduce these columns with their own
conventions. @c ccdskycounts is a sky flux in nanomaggies per DECam-sized
(0.262") pixel and @c ccdzpt = 22.5, the AB zero point for nanomaggies.
@c skyrms = 1e-9 is a placeholder that passes the skyrms cuts, and
@c ccd_cuts is a 0/1 quality flag rather than a bitmask. Their @c mjd_obs
values are on the TAI time scale, not UTC (a difference of about 35 s,
negligible here). Extra columns not in survey-ccds: @c camcol (the SDSS
camera column) and @c airmass2 (BOSS, a recomputed airmass).
.
@par Pixel scale (0.262)
The number 0.262 that appears throughout is the DECam pixel scale: one
pixel spans 0.262 arcsec, so a pixel covers 0.262^2 = 0.0686 arcsec^2.
Dividing a per-pixel sky level by 0.262**2 gives a level per arcsec^2, and
multiplying a per-arcsec^2 level by 0.262**2 gives a level per DECam pixel.
.
With these conventions the sky brightness used throughout,
-2.5 log10(ccdskycounts / 0.262^2) + ccdzpt, is in mag/arcsec^2. This
matches survey-ccds @c ccdskysb, except that ccdskysb uses the camera's
nominal zero point while this code uses the per-CCD @c ccdzpt.

Supported data sets:
  - DECam photometry: Legacy Surveys DR9 survey-ccds (default; CCD N4 only).
  - SDSS imaging photometry: the SDSS frame list (window_flist), converted
    to the common format by sdss_flist_to_ccds().
  - BOSS spectroscopic sky fluxes, as output by Parker Fagrelius's code
    and converted to the common format by parker_to_ccds().

Typical use (from the presentation):
@code
    import sfu
    ccds, sfudat, sky = sfu.sfu_data()
    moonalt, moonphase = sfu.get_moon_alt(ccds)
    fit, prediction = sfu.sky_fit(ccds, sky, sfudat, moonalt)
@endcode

@note Input file paths are hard-coded to NERSC (/global/...) locations.
@note parker_to_ccds(), sdss_flist_to_ccds(), sfu_plot() and plot_model()
      need Eddie Schlafly's private helper module @c util_efs, which is not
      included in this repository. The fitting functions do not need it.

@author Edward F. Schlafly (code); documentation added later.
"""
import numpy as np
from astropy.io import fits, ascii
from astropy.time import Time
import ephem
import scipy.signal


def parker_to_ccds(fnames):
    """!
    @brief Convert the output of Parker Fagrelius's BOSS sky code into the
           common survey-ccds-like format.

    @details "parker_to_ccds" = Parker's format -> common "ccds" format.
    Parker Fagrelius's code produces tables of sky fluxes measured by BOSS
    sky fibres at a single wavelength, one row per exposure. This function
    converts those tables into the same structure, units and conventions as
    the DECam survey-ccds data (fluxes in nanomaggies per DECam pixel, zero
    point 22.5), so that all data sets go through the same fitting code.

    @param fnames  Iterable of output files from Parker's code, readable by
                   astropy.io.ascii. Used
                   columns: TAI-BEG, TAI-END (s), AIRMASS, RA, DEC (deg),
                   SKY (1e-17 erg/s/cm^2/A per fibre), WAVE (nm), PHOTO
                   (1 = photometric).
    @return Structured numpy array with fields mjd_obs, airmass, airmass2,
            ccdskycounts, filter, ccdzpt, ccd_cuts, skyrms, ra, dec, camcol.
            @c filter holds the wavelength as a string (e.g. '400.0');
            @c camcol is left at 0.

    @note @c airmass2 is recomputed from RA/Dec and time at Apache Point;
          the fits use the header @c airmass.
    """
    import util_efs
    pskies = [ascii.read(f) for f in fnames]
    nrec = np.sum([len(psky) for psky in pskies])
    out = np.zeros(nrec, dtype=[
        ('mjd_obs', 'f8'), ('airmass', 'f4'), ('airmass2', 'f4'),
        ('ccdskycounts', 'f4'),
        ('filter', 'U6'), ('ccdzpt', 'f4'), ('ccd_cuts', 'i8'),
        ('skyrms', 'f4'), ('ra', 'f8'), ('dec', 'f8'), ('camcol', 'i4')])
    startind = 0
    for psky in pskies:
        i, j = startind, startind + len(psky)
        # Mid-exposure time: TAI seconds -> MJD (TAI) -> MJD.
        mjd = Time((psky['TAI-BEG']+psky['TAI-END'])/60/60/24/2,
                   format='mjd', scale='tai').mjd
        out['mjd_obs'][i:j] = mjd
        out['airmass'][i:j] = psky['AIRMASS']
        # Independent airmass check at Apache Point Observatory (lat, lon).
        altaz = util_efs.rdllmjd2altaz(psky['RA'], psky['DEC'],
                                       32.779595, -105.820327, mjd,
                                       precess=False)
        airmass2 = util_efs.alt2airmass(altaz[0])
        out['airmass2'][i:j] = airmass2
        # EFS: convert to per DECam pixel units
        # (BOSS fibre is 2" in diameter, i.e. pi arcsec^2; a DECam pixel is
        # 0.262" on a side.)
        out['ccdskycounts'][i:j] = psky['SKY']*0.262**2/np.pi
        # EFS: convert from /A to /Hz
        # EFS: multiply by dlambda/dv = lambda / nu = lambda^2/c
        # EFS: c = 3e17 nm/s
        # (The code works in Angstrom: WAVE*10 converts nm -> A and
        # c = 3e18 A/s. The 1e-17 restores the BOSS flux unit.)
        out['ccdskycounts'][i:j] *= 1e-17*(psky['WAVE']*10)**2/(3e18)
        # EFS: now do the gymnastics from erg/cm^2/s/Hz to nMgy
        # (1 maggy = 3631 Jy = 3631e-23 erg/s/cm^2/Hz; 1 nMgy = 1e-9 maggy.)
        out['ccdskycounts'][i:j] *= 1e23 * 1e9 / 3631.
        out['filter'][i:j] = str(psky['WAVE'][0])
        # Zero point 22.5 mag <=> flux expressed in nanomaggies.
        out['ccdzpt'][i:j] = 22.5
        # Flag non-photometric exposures as bad.
        out['ccd_cuts'][i:j] = psky['PHOTO'] != 1
        # Dummy positive value so the skyrms cuts in sky_fit() pass.
        out['skyrms'][i:j] = 1e-9
        out['ra'][i:j] = psky['RA']
        out['dec'][i:j] = psky['DEC']
        startind += len(psky)
    return out


def sdss_flist_to_ccds(flist):
    """!
    @brief Convert the SDSS frame list ("flist") into the common
           survey-ccds-like format.

    @details "sdss_flist_to_ccds" = SDSS frame list -> common "ccds" format.
    This brings the SDSS imaging sky measurements into the same structure,
    units and conventions as the DECam survey-ccds data (fluxes in
    nanomaggies per DECam pixel, zero point 22.5), so that all data sets go
    through the same fitting code.

    Each SDSS field is imaged in five filters (ugriz) at slightly
    different times (drift scanning), so every input row becomes five output
    rows, interleaved as [u, g, r, i, z, u, g, ...]. Airmass is computed from
    position and time at Apache Point.

    @param flist  SDSS frame list as a structured array (window_flist.fits).
                  Used columns: TAI
                  (N x 5, seconds), RA, DEC (deg), skyflux (N x 5,
                  nanomaggies per arcsec^2), score (field quality), camcol.
    @return Structured numpy array with fields mjd_obs, airmass,
            ccdskycounts, filter, ccdzpt, ccd_cuts, skyrms, ra, dec, camcol.

    @note Fields with score < 0.6 are flagged in @c ccd_cuts.
    """
    import util_efs
    out = np.zeros(len(flist)*5, dtype=[
        ('mjd_obs', 'f8'), ('airmass', 'f4'), ('ccdskycounts', 'f4'),
        ('filter', 'U1'), ('ccdzpt', 'f4'), ('ccd_cuts', 'i8'),
        ('skyrms', 'f4'), ('ra', 'f8'), ('dec', 'f8'), ('camcol', 'i4')])
    nfilter = flist['TAI'].shape[1]
    # TAI seconds -> MJD, one time per filter.
    mjd = Time(flist['TAI']/(24*60*60), format='mjd', scale='tai').mjd
    filters = 'ugriz'
    for i in range(5):
        # EFS: eyeballed from Google Maps!
        # (Apache Point Observatory latitude and longitude, in degrees.)
        altaz = util_efs.rdllmjd2altaz(flist['RA'], flist['DEC'],
                                       32.779595, -105.820327, mjd[:, i],
                                       precess=False)
        airmass = util_efs.alt2airmass(altaz[0])
        out['mjd_obs'][i::nfilter] = mjd[:, i]
        out['airmass'][i::nfilter] = airmass
        # Per arcsec^2 -> per DECam pixel (0.262" pixels).
        out['ccdskycounts'][i::nfilter] = flist['skyflux'][:, i]*0.262**2
        out['ccd_cuts'][i::nfilter] = flist['score'] < 0.6
        out['filter'][i::nfilter] = filters[i]
        out['ra'][i::nfilter] = flist['RA']
        out['dec'][i::nfilter] = flist['DEC']
        out['camcol'][i::nfilter] = flist['camcol']
    # Zero point 22.5 mag <=> flux expressed in nanomaggies.
    out['ccdzpt'] = 22.5
    # Dummy positive value so the skyrms cuts in sky_fit() pass.
    out['skyrms'] = 1e-9
    return out


def sfu_data(sdss=False, lagdays=0, smoothsfu=0, ccds=None):
    """!
    @brief Load exposures, match each to F10.7, and compute sky brightness.

    @param sdss       If True (and @p ccds is None), load SDSS imaging data;
                      otherwise load DECam DR9 survey-ccds.
    @param lagdays    Lag in days: each exposure is matched to the F10.7
                      value from @p lagdays days earlier.
    @param smoothsfu  If > 0, Gaussian-smooth the F10.7 series. The series is
                      first resampled to 0.1-day steps, so the Gaussian sigma
                      is @p smoothsfu / 10 days (e.g. 300 -> 30 days).
    @param ccds       Optional pre-built exposure table (e.g. from
                      parker_to_ccds()); if given, nothing is loaded from disk.
    @return Tuple (ccds, decamsfu, sky):
            - ccds:     exposure table (DECam: only CCD N4, near the centre
                        of the focal plane).
            - decamsfu: F10.7 (sfu) interpolated to each exposure time.
            - sky:      sky brightness in mag/arcsec^2.

    @note F10.7 is the Penticton "corrflux" column (presumably the flux
          adjusted to 1 AU), with a 5-sample median filter applied.
    @note np.interp holds the end values constant outside the F10.7 date
          range, so exposures outside it receive the first/last value.
    """
    if ccds is None:
        if sdss:
            flist = fits.getdata(
                '/global/u1/s/schlafly/desi/margin/dat/window_flist.fits')
            ccds = sdss_flist_to_ccds(flist)
        else:
            ccds = fits.getdata(
                '/global/cfs/cdirs/cosmo/data/legacysurvey/dr9/'
                'survey-ccds-decam-dr9.kd.fits')
            # One CCD per exposure: N4, near the centre of the focal plane.
            ccds = ccds[ccds['ccdname'] == 'N4']
    sfu = ascii.read(
        '/global/cfs/cdirs/desi/users/djschleg/penticton_radio_flux.csv')
    sfumjd = Time(sfu['jd'], format='jd').mjd
    sfuflux = sfu['corrflux']
    sfuflux = scipy.signal.medfilt(sfuflux, 5)
    # EFS: get rid of rare single measurement outliers
    # (This comment refers to the median filter on the line above.)
    if smoothsfu > 0:
        # Resample onto a uniform 0.1-day grid, then Gaussian-smooth.
        nday = np.max(sfumjd) - np.min(sfumjd)
        xx = np.linspace(np.min(sfumjd), np.max(sfumjd), int(nday)*10)
        sfuflux = np.interp(xx, sfumjd, sfuflux)
        from scipy.ndimage import gaussian_filter
        sfuflux = gaussian_filter(sfuflux, smoothsfu)
        sfumjd = xx
    decamsfu = np.interp(ccds['mjd_obs']-lagdays, sfumjd, sfuflux)
    # Sky per pixel -> per arcsec^2 -> mag/arcsec^2 using the CCD zero point
    # (DECam: ccdskycounts in ADU/s, ccdzpt in AB mag for 1 count/s).
    sky = (
        -2.5*np.log10(ccds['ccdskycounts']/0.262**2) +
        ccds['ccdzpt'])
    return ccds, decamsfu, sky


def get_moon_alt(ccds, sdss=False):
    """!
    @brief Compute the Moon's altitude and phase at each exposure time.

    @param ccds  Exposure table with an @c mjd_obs field.
    @param sdss  If True, use Apache Point Observatory (SDSS/BOSS);
                 otherwise use Cerro Tololo (DECam).
    @return Tuple (moonalt, moonphase): altitude in degrees and illuminated
            fraction (0-1), one value per exposure.

    @note PyEphem dates are Dublin Julian Days (JD - 2415020), hence the
          conversion from MJD below.
    @note EFS: (personal communication, recalling this work) the data are
          used only when the Moon is down, as otherwise the sky is too
          bright. In the code this is the @c moonalt < 0 cut in sky_fit()
          and sfu_plot(); @c moonphase is returned but not used in any cut.
    """
    moon = ephem.Moon()
    tel = ephem.Observer()
    if not sdss:
        # Cerro Tololo Inter-American Observatory (Blanco/DECam).
        tel.lat = np.radians(-30.271)
        tel.lon = np.radians(-71.088)
        tel.elevation = 2207
    else:
        # Apache Point Observatory (SDSS/BOSS).
        tel.lat = np.radians(32.779595)
        tel.lon = np.radians(-105.820327)
        tel.elevation = 2778
    moonalt = []
    moonphase = []
    from tqdm import tqdm
    for djd0 in tqdm(ccds['mjd_obs']+2400000.5-2415020):
        tel.date = djd0
        moon.compute(tel)
        moonalt.append(moon.alt)
        moonphase.append(moon.moon_phase)
    return np.degrees(np.array(moonalt)), np.array(moonphase)


def sfu_plot(ccds, sky, sfu, moonalt, sdss=False, yranges=None):
    """!
    @brief Plot sky brightness against F10.7, one panel per filter.

    @details Uses good exposures with the Moon below the horizon and airmass
    < 1.2, shown as a binned 2-D histogram (5 sfu x 0.1 mag bins) with the
    median sky brightness as a dashed line. These are the "sky vs. SFU"
    panels in the 2021 presentation.

    @param ccds     Exposure table.
    @param sky      Sky brightness (mag/arcsec^2), one per exposure.
    @param sfu      F10.7 (sfu), one per exposure.
    @param moonalt  Moon altitude (deg), one per exposure.
    @param sdss     If True, plot ugriz; otherwise grz (only used when
                    @p yranges is None).
    @param yranges  Optional dict {filter: [ymin, ymax]}; its keys also set
                    the filters plotted.
    """
    import util_efs
    from matplotlib import pyplot as p
    if yranges is None:
        yranges = dict(u=[21.4, 22.8], g=[21.4, 22.7], r=[20.4, 21.7],
                       i=[19.4, 21.4], z=[18.1, 19.9])
        filtlist = 'grz' if not sdss else 'ugriz'
    else:
        filtlist = yranges.keys()
    for i, f in enumerate(filtlist):
        p.subplot(len(filtlist), 1, i+1)
        m = ((ccds['ccd_cuts'] == 0) & (ccds['filter'] == f) &
             (moonalt < 0) &
             (ccds['airmass'] < 1.2))

        util_efs.scatterplot(sfu[m], sky[m], xbin=5, yrange=yranges[f],
                             ybin=0.1, cmap='binary')
        p.grid()
        p.text(0.9, 0.9, f, transform=p.gca().transAxes)
        medsky = np.nanmedian(sky[m])
        p.axhline(medsky, linestyle='--')
        p.xlabel('sfu')
        p.ylabel(f'{f} sky mag')


def model(param, ccds, sfu, depole, nfourier=4):
    """!
    @brief Evaluate the linear sky-brightness model.

    @details
    @code
        mod = param[0]                       # constant (dark sky)
            + param[1] * (airmass - 1)       # airmass
            + param[2] * (sfu - 70)          # solar activity
            + param[3] * depole              # zodiacal light (distance
                                             #   from ecliptic pole)
            + seasonal Fourier terms         # param[4:]
    @endcode
    The seasonal terms are cos/sin pairs with periods 365.25/k days,
    k = 1 ... nfourier/2 (nfourier = 4 gives annual + semi-annual).

    @param param     Parameter vector of length 4 + @p nfourier.
    @param ccds      Exposure table with @c mjd_obs and @c airmass.
    @param sfu       F10.7 (sfu), one per exposure.
    @param depole    Angular distance from the (nearer) ecliptic pole,
                     normalised to [0, 1] by dividing by 90 deg: 0 at an
                     ecliptic pole, 1 on the ecliptic. One per exposure;
                     every caller computes it with dfromeclipticpole().
                     EFS: (personal communication) assumed to be the
                     distance from the ecliptic pole. Verified from
                     dfromeclipticpole(): (90 - |beta|) / 90, and
                     90 - |beta| is exactly the angle to the nearer pole.
    @param nfourier  Number of Fourier terms (must be even).
    @return Model sky flux, one per exposure, in the units of @p param
            (linear flux per arcsec^2).

    @note param[0] is the sky at zenith (X = 1), at the ecliptic pole
          (depole = 0) and at 70 sfu, with the seasonal terms averaging to
          zero. Coefficients normalised by param[0] are therefore fractions
          of this darkest-case sky, not of a typical sky.
    @note param[3] is the extra sky brightness on the ecliptic relative to
          the ecliptic pole. The zodiacal term is linear in ecliptic
          latitude only; it does not depend on angular distance from the
          Sun (solar elongation).
    """
    seasonal = 0
    for i in range(nfourier//2):
        omega = 2*np.pi*(i+1) / 365.25
        seasonal += (param[4+2*i]*np.cos(ccds['mjd_obs']*omega) +
                     param[4+2*i+1]*np.sin(ccds['mjd_obs']*omega))
    mod = (param[0] + (ccds['airmass']-1)*param[1] +
           (sfu-70)*param[2] + depole*param[3] +
           (seasonal))
    return mod


def sky_fit(ccds, sky, sfu, moonalt, nfourier=4, filters='ugriz'):
    """!
    @brief Fit model() to the sky brightness, separately for each filter.

    @details Selection: Moon below the horizon, 0 < skyrms < 0.4 (counts/s
    for DECam, see the file header),
    15 < sky < 25 mag/arcsec^2 and ccd_cuts == 0. Sky magnitudes are
    converted to linear flux (10^(-0.4 mag), i.e. maggies per arcsec^2) and
    fitted by robust least squares (soft_l1 loss), assuming a 10% error on
    each point (relative to the median sky).

    @param ccds      Exposure table.
    @param sky       Sky brightness (mag/arcsec^2), one per exposure.
    @param sfu       F10.7 (sfu), one per exposure.
    @param moonalt   Moon altitude (deg), one per exposure.
    @param nfourier  Number of seasonal Fourier terms (even).
    @param filters   Filters to fit; filters with no data are skipped.
    @return Tuple (out, modelsky_mag):
            - out:          list of scipy.optimize.OptimizeResult, one per
                            filter actually fitted (best-fit parameters
                            in @c .x).
            - modelsky_mag: model sky (mag/arcsec^2) for every exposure in
                            a fitted filter, including those that failed the
                            selection cuts.

    @warning The model prediction uses the default nfourier=4 regardless of
             the @p nfourier argument.
    @warning Because filters without data are skipped, the length and order
             of @c out depend on the data (relevant for
             print_bootstrap_results()).
    """
    out = []
    modelsky = np.zeros(len(ccds), dtype='f4')
    from astropy.coordinates import SkyCoord
    from astropy import units as u
    if nfourier % 2 != 0:
        raise ValueError('number of fourier components must be multiple of 2')
    for filter in filters:
        if np.sum(ccds['filter'] == filter) == 0:
            continue
        m = ((moonalt < 0) & (ccds['filter'] == filter) &
             (ccds['skyrms'] < 0.4) & (sky > 15) & (sky < 25) &
             (ccds['skyrms'] > 0) & (ccds['ccd_cuts'] == 0))
        # EFS: claim is that for these observations, we should get a linear
        # EFS: relationship
        # EFS: between airmass, sfu, and sky brightness.

        skyflux = 10.**(-sky[m]/2.5)
        ccdsm = ccds[m]
        sfum = sfu[m]
        medsky = np.median(skyflux)
        depole = dfromeclipticpole(ccdsm['ra'], ccdsm['dec'])

        def chi(param):
            """!
            @brief Residuals for least_squares: (data - model) / (0.1 * median sky).
            """
            modsky = model(param, ccdsm, sfum, depole, nfourier=nfourier)
            return (skyflux - modsky)/(0.1*medsky)

        from scipy.optimize import least_squares
        # Start from a constant sky at the median level.
        guess = [medsky, 0, 0, 0] + [0]*nfourier
        res = least_squares(chi, guess, loss='soft_l1')
        # Evaluate the best-fit model for every exposure in this filter.
        m = ccds['filter'] == filter
        depole = dfromeclipticpole(ccds['ra'][m], ccds['dec'][m])
        modelsky[m] = model(res.x, ccds[m], sfu[m], depole)
        out.append(res)
    return out, -2.5*np.log10(modelsky)


def dfromeclipticpole(ra, dec):
    """!
    @brief Normalised angular distance from the nearest ecliptic pole.

    @details Computed as (90 - |beta|) / 90, where beta is the ecliptic
    latitude: 0 at an ecliptic pole, 1 on the ecliptic. Used as a simple
    proxy for zodiacal-light brightness.

    @param ra   Right ascension (deg).
    @param dec  Declination (deg).
    @return Array of values in [0, 1].
    """
    from astropy.coordinates import SkyCoord
    from astropy import units as u
    coord = SkyCoord(ra=ra*u.deg, dec=dec*u.deg)
    beta = coord.barycentricmeanecliptic.lat.to(u.deg).value
    dfromeclipticpole = (90-np.abs(beta))/90
    return dfromeclipticpole


def sky_fit_one_bootstrap(ccds, sky, sfu, moonalt, filters='ugriz'):
    """!
    @brief Run sky_fit() once on a month-block bootstrap resample.

    @details Exposures are grouped into consecutive 30-day blocks from the
    first exposure. As many blocks as exist are drawn with replacement, and
    all exposures in the drawn blocks are refitted. Resampling whole months
    keeps correlated exposures (same nights, same season) together.

    @param ccds     Exposure table.
    @param sky      Sky brightness (mag/arcsec^2).
    @param sfu      F10.7 (sfu).
    @param moonalt  Moon altitude (deg).
    @param filters  Filters to fit.
    @return Output of sky_fit() for the resampled data.

    @note EFS: (personal communication, recalling this work) sky_fit()
          presumably fits the model, after getting the ecliptic pole
          distance. The bootstrap throws out a random set of months, or
          repeats a random set of months, and fits again and again to get
          better error bars; that is where the error bars in the final
          results come from.
    @note Verified against the code. sky_fit() fits model() (calling
          dfromeclipticpole() first), and this function draws months with
          replacement: a given month can appear several times or not at all
          (on average about 37% of months are left out of each draw). The
          error bars are the standard deviations of the parameters across
          realisations, computed in print_bootstrap_results(). They match
          "Uncertainties via bootstrap resampling by month" in the 2021
          presentation, which also calls them underestimates.
    @note Blocks with no exposures (e.g. telescope shutdowns) can still be
          drawn, so the size of the resampled data set varies from draw to
          draw.
    @note Uses the global numpy random state (no seed). Always fits with
          the default nfourier=4.
    """
    days = ccds['mjd_obs'] - np.min(ccds['mjd_obs'])
    monthind = (days / 30).astype('i4')
    nmonth = np.max(monthind)+1
    monthstouse = (np.random.rand(nmonth)*nmonth).astype('i4')
    newind = []
    for month in monthstouse:
        newind.append(np.flatnonzero(monthind == month))
    newind = np.concatenate(newind)
    return sky_fit(ccds[newind], sky[newind], sfu[newind], moonalt[newind],
                   filters=filters)


def sky_fit_bootstraps(ccds, sky, sfu, moonalt, nbootstrap=10,
                       filters='ugriz'):
    """!
    @brief Repeat sky_fit_one_bootstrap() @p nbootstrap times.

    @param ccds        Exposure table.
    @param sky         Sky brightness (mag/arcsec^2).
    @param sfu         F10.7 (sfu).
    @param moonalt     Moon altitude (deg).
    @param nbootstrap  Number of bootstrap realisations.
    @param filters     Filters to fit.
    @return List of sky_fit() outputs, one per realisation.
    """
    return [sky_fit_one_bootstrap(ccds, sky, sfu, moonalt, filters=filters)
            for i in range(nbootstrap)]


def print_bootstrap_results(res, filters=None):
    """!
    @brief Print the bootstrap mean and standard deviation of the fit
           parameters for each filter.

    @details For each filter, two blocks are printed:
      1. Absolute values: constant and airmass coefficient in
         nanomaggies/arcsec^2, solar coefficient in nanomaggies/arcsec^2 per
         100 sfu.
      2. The same values divided by the constant term, i.e. as fractions of
         the dark sky (the numbers quoted in the 2021 presentation).
    Each block is "mean" on one line and "std" beneath it.

    @param res      Output of sky_fit_bootstraps().
    @param filters  Filter labels, in the order they were fitted. If None,
                    assume 'ugriz' when 5 filters were fitted, else 'grz'.

    @note Only the constant, airmass and solar terms are printed.
    """
    nfilter = len(res[0][0])
    if filters is None:
        if nfilter == 5:
            filter = 'ugriz'
        else:
            filter = 'grz'
    else:
        filter = filters
    for i, f in enumerate(filter):
        param = np.array([r[0][i].x for r in res])
        # Solar coefficient per 100 sfu; maggies -> nanomaggies.
        param[:, 2] *= 100
        param /= 1e-9
        parammn = np.mean(param, axis=0)
        paramstd = np.std(param, axis=0)
        # Normalise each realisation by its own constant (dark-sky) term.
        param2 = param / param[:, 0][:, None]
        paramstd2 = np.std(param2, axis=0)
        parammn2 = np.mean(param2, axis=0)
        spacestr = ' '*(len(f)+2)
        print(f'{f}: {parammn[0]:5.2f} + '
              f'{parammn[1]:5.2f}*(X-1) + {parammn[2]:5.2f}*(SFU-70)/100')
        print(spacestr + f'{paramstd[0]:5.2f}   ' +
              f'{paramstd[1]:5.2f}         {paramstd[2]:5.2f}')

        print(f'{f}: {parammn2[0]:5.2f} + '
              f'{parammn2[1]:5.2f}*(X-1) + {parammn2[2]:5.2f}*(SFU-70)/100')
        print(spacestr + f'{paramstd2[0]:5.2f}   '
              f'{paramstd2[1]:5.2f}         {paramstd2[2]:5.2f}')
        print('')


def plot_model(ccds, sky, sfu, moonalt, modelparam, yrange=[0, 10]):
    """!
    @brief Plot observed and model sky level against time, with the model
           split into its components.

    @details Draws the data (binned in 60-day steps) and the full model (red)
    in nanomaggies/arcsec^2 against days since the first exposure, then
    overlays each component on its own: constant, airmass, SFU, zodiacal
    light and seasonal (all Fourier terms together). These are the
    "Modeling ... photometry" panels in the 2021 presentation.

    @param ccds        Exposure table (normally pre-selected to one filter
                       and the fit cuts).
    @param sky         Sky brightness (mag/arcsec^2).
    @param sfu         F10.7 (sfu).
    @param moonalt     Moon altitude (deg); unused.
    @param modelparam  Best-fit parameter vector (e.g. sky_fit(...)[0][k].x).
    @param yrange      y-axis range for the binned data/model curves.

    @note Assumes nfourier=4.
    """
    # EFS: want a data plot
    # EFS: want a model plot overlaid
    # EFS: maybe want a residual plot
    # EFS: want the components of the model?
    from matplotlib import pyplot as p
    import util_efs
    startmjd = np.min(ccds['mjd_obs'])
    util_efs.scatterplot(ccds['mjd_obs'] - startmjd, 10.**(-0.4*sky)*10**9,
                         xbin=60, ybin=0.1, yrange=yrange, nograyscale=True,
                         steps=False)
    depole = dfromeclipticpole(ccds['ra'], ccds['dec'])
    skymodel = model(modelparam, ccds, sfu, depole, nfourier=4)
    util_efs.scatterplot(ccds['mjd_obs'] - startmjd,  skymodel*10**9,
                         xbin=60, ybin=0.1, yrange=yrange, nograyscale=True,
                         steps=False, linecolor='red')
    p.xlabel('days since survey start')
    p.ylabel('sky level (nMgy/arcsec^2)')
    nparam = 5
    labels = ['constant', 'airmass', 'SFU', 'zodi', 'seasonal']
    # Zero all parameters except component i (i = 4: all seasonal terms).
    for i in range(nparam):
        jj = np.arange(len(modelparam))
        keep = jj == i if i <= 3 else jj >= i
        tmodel = model(np.array(modelparam)*keep, ccds, sfu, depole,
                       nfourier=4)
        s = np.argsort(ccds['mjd_obs'])
        p.plot(ccds['mjd_obs'][s]-startmjd, tmodel[s]*10**9, label=labels[i])
    p.legend(loc='upper right')
