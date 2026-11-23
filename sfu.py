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

@par Flow of the data
@verbatim
    parker_to_ccds()      BOSS  -> common format   (optional inputs)
    sdss_flist_to_ccds()  SDSS  -> common format
            |
    sfu_data()            exposures + F10.7 -> ccds, decamsfu, sky
    get_moon_alt()        Moon altitude and phase of each exposure
            |
    sfu_plot()            look at sky against F10.7 (no model)
    sky_fit()             fit model() in each filter
      dfromeclipticpole()   its zodiacal-light input
            |
    sky_fit_bootstraps()  refit with random months, for error bars
      sky_fit_one_bootstrap()
    print_bootstrap_results()
    plot_model()          data, model and its components against time
@endverbatim

@par Arrays used throughout
With N exposures, @c ccds is a table of N rows, and @c sky, @c sfu and
@c moonalt are arrays of N values in the same order: entry k of each belongs
to the same exposure. Selections are made with a mask @c m, an array of N
True/False values; x[m] keeps the entries of x where m is True. Single
columns are read by name, e.g. ccds['airmass'].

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
    sky fibres at a single wavelength. This function converts those tables
    into the same structure, units and conventions as the DECam survey-ccds
    data (fluxes in nanomaggies per DECam pixel, zero point 22.5), so that
    all data sets go through the same fitting code.

    Steps:
      1. Read every file into its own table.
      2. Create one empty output array long enough for all the rows.
      3. Copy each table into its own section, rows i to j-1, of the output,
         converting units on the way.

    Example: 4 files of 100 rows give a list of 4 tables and an output array
    of 400 rows. File 1 fills rows 0-99, file 2 fills rows 100-199, and so on.

    @param fnames  Iterable of output files from Parker's code, readable by
                   astropy.io.ascii. Used
                   columns: TAI-BEG, TAI-END (s), AIRMASS, RA, DEC (deg),
                   SKY (1e-17 erg/s/cm^2/A per fibre), WAVE (nm), PHOTO
                   (1 = photometric).
    @return Structured numpy array with fields mjd_obs, airmass, airmass2,
            ccdskycounts, filter, ccdzpt, ccd_cuts, skyrms, ra, dec, camcol.
            @c filter holds the wavelength as a string (e.g. '400.0');
            @c camcol is left at 0.

    @note Inferred from how the columns are used, not confirmed with a file:
          one row is one exposure, SKY is per 2" fibre, and WAVE is in nm.
    @note Each file is taken to hold one wavelength. Files for different
          wavelengths may therefore describe the same exposures.
    @note @c airmass2 is recomputed from RA/Dec and time at Apache Point;
          the fits use the header @c airmass.
    """
    import util_efs
    # One astropy Table per file: a list of tables, not of exposures.
    pskies = [ascii.read(f) for f in fnames]
    # Total number of rows in all the files.
    nrec = np.sum([len(psky) for psky in pskies])
    # Empty output. 'f8'/'f4' = 64/32-bit float, 'i8'/'i4' = 64/32-bit
    # integer, 'U6' = text of up to 6 characters.
    out = np.zeros(nrec, dtype=[
        ('mjd_obs', 'f8'), ('airmass', 'f4'), ('airmass2', 'f4'),
        ('ccdskycounts', 'f4'),
        ('filter', 'U6'), ('ccdzpt', 'f4'), ('ccd_cuts', 'i8'),
        ('skyrms', 'f4'), ('ra', 'f8'), ('dec', 'f8'), ('camcol', 'i4')])
    startind = 0
    for psky in pskies:
        # This file fills rows i, i+1, ..., j-1 of the output.
        i, j = startind, startind + len(psky)
        # Mid-exposure time: TAI seconds -> MJD (TAI) -> MJD.
        # (BEG+END)/2 is the middle of the exposure, and /60/60/24 turns
        # seconds into days.
        mjd = Time((psky['TAI-BEG']+psky['TAI-END'])/60/60/24/2,
                   format='mjd', scale='tai').mjd
        out['mjd_obs'][i:j] = mjd
        out['airmass'][i:j] = psky['AIRMASS']
        # Independent airmass check at Apache Point Observatory (lat, lon).
        # altaz[0] is taken as the altitude of the field above the horizon.
        altaz = util_efs.rdllmjd2altaz(psky['RA'], psky['DEC'],
                                       32.779595, -105.820327, mjd,
                                       precess=False)
        airmass2 = util_efs.alt2airmass(altaz[0])
        out['airmass2'][i:j] = airmass2
        # The next three statements convert the units of the sky flux:
        #   1e-17 erg/s/cm^2/A per fibre -> the same, per DECam pixel
        #   -> erg/s/cm^2/Hz per pixel   -> nanomaggies per pixel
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
        # The wavelength of the first row labels the whole file. It plays the
        # part of the filter name, so sky_fit() fits each wavelength alone.
        out['filter'][i:j] = str(psky['WAVE'][0])
        # Zero point 22.5 mag <=> flux expressed in nanomaggies.
        out['ccdzpt'][i:j] = 22.5
        # Flag non-photometric exposures as bad.
        # (The comparison gives True/False, stored as 1/0; 0 means good.)
        out['ccd_cuts'][i:j] = psky['PHOTO'] != 1
        # Dummy positive value so the skyrms cuts in sky_fit() pass.
        out['skyrms'][i:j] = 1e-9
        out['ra'][i:j] = psky['RA']
        out['dec'][i:j] = psky['DEC']
        # The next file starts where this one ended.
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

    Example: input row 0 becomes output rows 0-4 (its u, g, r, i, z) and input
    row 1 becomes output rows 5-9. The slice [i::5] means "start at row i and
    take every 5th row", so [0::5] is every u row, [1::5] every g row, etc.

    @param flist  SDSS frame list as a structured array (window_flist.fits).
                  Used columns: TAI
                  (N x 5, seconds), RA, DEC (deg), skyflux (N x 5,
                  nanomaggies per arcsec^2), score (field quality), camcol.
    @return Structured numpy array with fields mjd_obs, airmass,
            ccdskycounts, filter, ccdzpt, ccd_cuts, skyrms, ra, dec, camcol;
            5 rows for each row of @p flist.

    @note Fields with score < 0.6 are flagged in @c ccd_cuts.
    """
    import util_efs
    # Empty output, five rows per input row. See parker_to_ccds() for the
    # meaning of the type codes 'f8', 'i4', 'U1', etc.
    out = np.zeros(len(flist)*5, dtype=[
        ('mjd_obs', 'f8'), ('airmass', 'f4'), ('ccdskycounts', 'f4'),
        ('filter', 'U1'), ('ccdzpt', 'f4'), ('ccd_cuts', 'i8'),
        ('skyrms', 'f4'), ('ra', 'f8'), ('dec', 'f8'), ('camcol', 'i4')])
    # Number of columns of TAI, i.e. number of filters (5).
    nfilter = flist['TAI'].shape[1]
    # TAI seconds -> MJD, one time per filter.
    # mjd has one row per field and one column per filter.
    mjd = Time(flist['TAI']/(24*60*60), format='mjd', scale='tai').mjd
    filters = 'ugriz'
    for i in range(5):
        # i = 0, 1, 2, 3, 4 for u, g, r, i, z.
        # EFS: eyeballed from Google Maps!
        # (Apache Point Observatory latitude and longitude, in degrees.)
        altaz = util_efs.rdllmjd2altaz(flist['RA'], flist['DEC'],
                                       32.779595, -105.820327, mjd[:, i],
                                       precess=False)
        airmass = util_efs.alt2airmass(altaz[0])
        # Fill every 5th output row, starting at row i: all rows of filter i.
        out['mjd_obs'][i::nfilter] = mjd[:, i]
        out['airmass'][i::nfilter] = airmass
        # Per arcsec^2 -> per DECam pixel (0.262" pixels).
        out['ccdskycounts'][i::nfilter] = flist['skyflux'][:, i]*0.262**2
        # True (stored as 1 = bad) for low-quality fields, else 0 = good.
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

    @details Two unrelated tables are read and joined by time.

    Table 1, @c sfu: one row per radio measurement of the Sun. It knows
    nothing about the telescope. Two columns are used (made-up values):
    @verbatim
        jd            corrflux
        2457001.33    150.0
        2457002.33    160.0
    @endverbatim

    Table 2, @c ccds: one row per exposure (made-up values, main columns):
    @verbatim
        mjd_obs    filter  airmass  ccdskycounts  ccdzpt  ra     dec
        57001.08   r       1.20     2.29          25.0    150.1  -20.3
        57001.09   g       1.22     1.10          25.1    151.4  -21.0
    @endverbatim

    Steps:
      1. Choose the exposure table. One of: the @p ccds passed in; SDSS; or
         DECam, keeping only the rows of CCD N4.
      2. Read the F10.7 table and clean it with a 5-sample median filter.
      3. Optionally smooth it in time (@p smoothsfu).
      4. Interpolate F10.7 to the time of each exposure.
      5. Compute the sky brightness of each exposure.

    Example: the two F10.7 times above are MJD 57000.83 and 57001.83. The
    exposure at 57001.08 is a quarter of the way between them, so (ignoring
    the median filter) its F10.7 is 150 + 0.25*(160-150) = 152.5 sfu. Its sky
    is -2.5*log10(2.29/0.262**2) + 25.0 = 21.19 mag/arcsec^2.

    @param sdss       If True (and @p ccds is None), load SDSS imaging data;
                      otherwise load DECam DR9 survey-ccds.
    @param lagdays    Lag in days: each exposure is matched to the F10.7
                      value from @p lagdays days earlier.
    @param smoothsfu  If > 0, Gaussian-smooth the F10.7 series. The series is
                      first resampled to 0.1-day steps, so the Gaussian sigma
                      is @p smoothsfu / 10 days (e.g. 300 -> 30 days).
    @param ccds       Optional pre-built exposure table (e.g. from
                      parker_to_ccds()); if given, no exposure table is loaded
                      from disk. The F10.7 table is always loaded.
    @return Tuple (ccds, decamsfu, sky), all of the same length and in the
            same order, so element k of each is the same exposure:
            - ccds:     exposure table (DECam: only CCD N4, near the centre
                        of the focal plane).
            - decamsfu: F10.7 (sfu) interpolated to each exposure time.
            - sky:      sky brightness in mag/arcsec^2: the magnitude of the
                        light from 1 arcsec^2 of sky.

    @warning The name @c sfu has three meanings. Here it is the F10.7 table
             (one row per radio measurement). In sfu_plot(), model(),
             sky_fit() and the functions after it, the argument @c sfu is the
             array returned here as @c decamsfu (one value per exposure). And
             @c sfu is the name of this module.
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
            # One row per CCD per exposure, with all the survey-ccds columns.
            ccds = fits.getdata(
                '/global/cfs/cdirs/cosmo/data/legacysurvey/dr9/'
                'survey-ccds-decam-dr9.kd.fits')
            # One CCD per exposure: N4, near the centre of the focal plane.
            # The comparison gives True/False for each row; indexing with it
            # keeps the True rows.
            ccds = ccds[ccds['ccdname'] == 'N4']
    sfu = ascii.read(
        '/global/cfs/cdirs/desi/users/djschleg/penticton_radio_flux.csv')
    # Julian Date -> Modified Julian Date (MJD = JD - 2400000.5), to match
    # ccds['mjd_obs'].
    sfumjd = Time(sfu['jd'], format='jd').mjd
    sfuflux = sfu['corrflux']
    # Replace each value by the median of itself, the 2 before and the 2
    # after. A lone spike (e.g. 152, 155, 999, 151, 153) disappears, and
    # slow changes are kept.
    sfuflux = scipy.signal.medfilt(sfuflux, 5)
    # EFS: get rid of rare single measurement outliers
    # (This comment refers to the median filter on the line above.)
    if smoothsfu > 0:
        # Resample onto a uniform 0.1-day grid, then Gaussian-smooth.
        # gaussian_filter counts in grid steps and not in days, so the steps
        # must be equal. That is why the series is resampled first.
        nday = np.max(sfumjd) - np.min(sfumjd)
        xx = np.linspace(np.min(sfumjd), np.max(sfumjd), int(nday)*10)
        sfuflux = np.interp(xx, sfumjd, sfuflux)
        from scipy.ndimage import gaussian_filter
        sfuflux = gaussian_filter(sfuflux, smoothsfu)
        sfumjd = xx
    # np.interp(x, xp, fp): the value at each time x on the straight lines
    # joining the points (xp, fp). With lagdays = 10, an exposure on day 100
    # gets the F10.7 of day 90.
    decamsfu = np.interp(ccds['mjd_obs']-lagdays, sfumjd, sfuflux)
    # Sky brightness in mag/arcsec^2. Why not just mag: a star has one total
    # brightness, but the sky covers everything, so the light collected grows
    # with the area looked at. "The magnitude of the sky" means nothing until
    # an area is chosen. The standard choice is 1 arcsec^2, so mag/arcsec^2
    # means "magnitude of the light from 1 arcsec^2 of sky" (it is not a
    # magnitude divided by an area).
    #   ccdskycounts           counts/s from one pixel
    #   / 0.262**2             counts/s from 1 arcsec^2 (a pixel covers
    #                          0.262**2 = 0.0686 arcsec^2)
    #   -2.5*log10(...)        counts/s -> magnitude, up to a constant
    #   + ccdzpt               that constant: the magnitude of 1 count/s
    sky = (
        -2.5*np.log10(ccds['ccdskycounts']/0.262**2) +
        ccds['ccdzpt'])
    return ccds, decamsfu, sky


def get_moon_alt(ccds, sdss=False):
    """!
    @brief Compute the Moon's altitude and phase at each exposure time.

    @details The altitude is the Moon's angle above the horizon: 90 deg is
    straight up, 0 is on the horizon, and negative means below the horizon
    (Moon down). The PyEphem package calculates it from a date and the
    position of the observatory. PyEphem handles one date at a time, so the
    function loops over the exposures, asks for the Moon at each one, and
    collects the answers.

    Example: for mjd_obs = 57001.08 the date given to PyEphem is
    57001.08 + 2400000.5 - 2415020 = 41981.58, which is 2014-12-10 01:55 UTC.

    @param ccds  Exposure table with an @c mjd_obs field.
    @param sdss  If True, use Apache Point Observatory (SDSS/BOSS);
                 otherwise use Cerro Tololo (DECam).
    @return Tuple (moonalt, moonphase): altitude in degrees and illuminated
            fraction (0 = new Moon, 1 = full Moon), one value per exposure,
            in the same order as @p ccds.

    @note PyEphem dates are Dublin Julian Days (JD - 2415020), hence the
          conversion from MJD below.
    @note The altitude is of the Moon's centre, as seen from the observatory.
          It includes PyEphem's default atmospheric refraction, which lifts
          the Moon by about 0.6 deg at the horizon.
    @note The DECam coordinates below differ from the usual values for
          Cerro Tololo (lat -30.17, lon -70.81) by 0.1 deg in latitude and
          0.3 deg in longitude. The effect is small: for random times it
          changes "Moon up/down" in about 0.1% of cases. To be confirmed with
          Eddie.
    @note EFS: (personal communication, recalling this work) the data are
          used only when the Moon is down, as otherwise the sky is too
          bright. In the code this is the @c moonalt < 0 cut in sky_fit()
          and sfu_plot(); @c moonphase is returned but not used in any cut.
    """
    # The two PyEphem objects: what to look at, and where from.
    moon = ephem.Moon()
    tel = ephem.Observer()
    # PyEphem takes angles in radians when they are given as numbers.
    # Latitude: south is negative. Longitude: west is negative.
    # Elevation: metres above sea level.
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
    # One entry will be appended to each list per exposure.
    moonalt = []
    moonphase = []
    # tqdm only draws a progress bar; it does not change the values.
    from tqdm import tqdm
    # Three day counts are involved. They differ only in which day is 0:
    #   MJD   Modified Julian Date (in ccds)     = JD - 2400000.5
    #   JD    Julian Date
    #   DJD   Dublin Julian Day (for PyEphem)    = JD - 2415020
    # so MJD + 2400000.5 is the JD, and JD - 2415020 is the DJD.
    # djd0 is the DJD of one exposure.
    for djd0 in tqdm(ccds['mjd_obs']+2400000.5-2415020):
        # Set the date, then calculate the Moon for that date and place.
        # compute() returns nothing; it updates moon.alt and moon.moon_phase.
        tel.date = djd0
        moon.compute(tel)
        moonalt.append(moon.alt)           # radians
        moonphase.append(moon.moon_phase)  # illuminated fraction, 0 to 1
    # Lists -> arrays, and altitude from radians to degrees.
    return np.degrees(np.array(moonalt)), np.array(moonphase)


def sfu_plot(ccds, sky, sfu, moonalt, sdss=False, yranges=None):
    """!
    @brief Plot sky brightness against F10.7, one panel per filter.

    @details Uses good exposures with the Moon below the horizon and airmass
    < 1.2, shown as a binned 2-D histogram (5 sfu x 0.1 mag bins) with the
    median sky brightness as a dashed line. These are the "sky vs. SFU"
    panels in the 2021 presentation.

    The airmass limit keeps the atmospheric path nearly the same for all the
    points, so that a trend with F10.7 is easier to see. This is a look at the
    raw data; no model is fitted. A fainter sky has a larger magnitude.

    @param ccds     Exposure table.
    @param sky      Sky brightness (mag/arcsec^2), one per exposure.
    @param sfu      F10.7 (sfu), one per exposure (the @c decamsfu of
                    sfu_data()).
    @param moonalt  Moon altitude (deg), one per exposure.
    @param sdss     If True, plot ugriz; otherwise grz (only used when
                    @p yranges is None).
    @param yranges  Optional dict {filter: [ymin, ymax]}; its keys also set
                    the filters plotted.

    @note The bin sizes and the 2-D histogram are read from the arguments of
          the private util_efs.scatterplot().
    """
    import util_efs
    from matplotlib import pyplot as p
    if yranges is None:
        # Vertical limits (mag/arcsec^2) of each filter's panel.
        yranges = dict(u=[21.4, 22.8], g=[21.4, 22.7], r=[20.4, 21.7],
                       i=[19.4, 21.4], z=[18.1, 19.9])
        filtlist = 'grz' if not sdss else 'ugriz'
    else:
        filtlist = yranges.keys()
    for i, f in enumerate(filtlist):
        # Stack the panels in one column; panel numbers start at 1.
        p.subplot(len(filtlist), 1, i+1)
        # m is True for the exposures to plot: no quality flag, this filter,
        # Moon down, and pointing not far from straight up.
        m = ((ccds['ccd_cuts'] == 0) & (ccds['filter'] == f) &
             (moonalt < 0) &
             (ccds['airmass'] < 1.2))

        util_efs.scatterplot(sfu[m], sky[m], xbin=5, yrange=yranges[f],
                             ybin=0.1, cmap='binary')
        p.grid()
        # Filter name in the top right corner. transAxes means that
        # (0.9, 0.9) is a fraction of the panel and not a data value.
        p.text(0.9, 0.9, f, transform=p.gca().transAxes)
        # nanmedian ignores undefined values (e.g. from a negative sky level).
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

    For nfourier = 4 the parameters are:
    @verbatim
        param[0]  c0   constant
        param[1]  c1   airmass
        param[2]  c2   solar, per sfu
        param[3]  c3   zodiacal light
        param[4]  a1   cosine, period 1 year
        param[5]  b1   sine,   period 1 year
        param[6]  a2   cosine, period 1/2 year
        param[7]  b2   sine,   period 1/2 year
    @endverbatim

    The model only evaluates the equation for given parameters. Finding the
    best parameters is the job of sky_fit().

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
    # One pass per wave: i = 0 is the yearly wave, i = 1 the half-yearly one.
    for i in range(nfourier//2):
        # Angular frequency in radians per day. mjd_obs*omega grows by 2*pi
        # in one period, so the cosine and sine then repeat.
        omega = 2*np.pi*(i+1) / 365.25
        # Pair i uses param[4], param[5] (i = 0) or param[6], param[7] (i = 1).
        # A cosine plus a sine together make a wave of any size and peak date.
        seasonal += (param[4+2*i]*np.cos(ccds['mjd_obs']*omega) +
                     param[4+2*i+1]*np.sin(ccds['mjd_obs']*omega))
    # Add up the terms; the arithmetic is done for all exposures at once.
    mod = (param[0] + (ccds['airmass']-1)*param[1] +
           (sfu-70)*param[2] + depole*param[3] +
           (seasonal))
    return mod


def sky_fit(ccds, sky, sfu, moonalt, nfourier=4, filters='ugriz'):
    """!
    @brief Fit model() to the sky brightness, separately for each filter.

    @details For each filter:
      1. Select the good exposures: Moon below the horizon,
         0 < skyrms < 0.4 (counts/s for DECam, see the file header),
         15 < sky < 25 mag/arcsec^2 and ccd_cuts == 0.
      2. Convert their sky magnitudes to linear flux (10^(-0.4 mag), i.e.
         maggies per arcsec^2), because light adds as flux.
      3. Compute the distance of each from the ecliptic pole.
      4. Find the parameters that make model() match the fluxes best, by
         robust least squares (soft_l1 loss), assuming a 10% error on each
         point (relative to the median sky).
      5. Evaluate the best model for every exposure in this filter, good or
         not, and store it.

    @param ccds      Exposure table.
    @param sky       Sky brightness (mag/arcsec^2), one per exposure.
    @param sfu       F10.7 (sfu), one per exposure.
    @param moonalt   Moon altitude (deg), one per exposure.
    @param nfourier  Number of seasonal Fourier terms (even).
    @param filters   Filters to fit; filters with no data are skipped.
                     Either a string of one-letter names ('grz') or a list of
                     names (needed for wavelengths, e.g. ['400.0']).
    @return Tuple (out, modelsky_mag):
            - out:          list of scipy.optimize.OptimizeResult, one per
                            filter actually fitted (best-fit parameters
                            in @c .x).
            - modelsky_mag: model sky (mag/arcsec^2) for every exposure in
                            a fitted filter, including those that failed the
                            selection cuts. Exposures in other filters get
                            infinity, from log10(0).

    @warning The model prediction uses the default nfourier=4 regardless of
             the @p nfourier argument.
    @warning Because filters without data are skipped, the length and order
             of @c out depend on the data (relevant for
             print_bootstrap_results()).
    @note The SkyCoord and units imports here are not used; they are used in
          dfromeclipticpole(), which imports them itself.
    """
    out = []
    # Predicted flux for every exposure, filled in filter by filter.
    modelsky = np.zeros(len(ccds), dtype='f4')
    from astropy.coordinates import SkyCoord
    from astropy import units as u
    # Cosines and sines come in pairs, so their total must be even.
    if nfourier % 2 != 0:
        raise ValueError('number of fourier components must be multiple of 2')
    for filter in filters:
        # Skip a filter with no exposures at all.
        if np.sum(ccds['filter'] == filter) == 0:
            continue
        # m is True for the exposures used in the fit. & means "and".
        # sky outside 15-25 (or undefined) is taken to be a bad measurement.
        m = ((moonalt < 0) & (ccds['filter'] == filter) &
             (ccds['skyrms'] < 0.4) & (sky > 15) & (sky < 25) &
             (ccds['skyrms'] > 0) & (ccds['ccd_cuts'] == 0))
        # EFS: claim is that for these observations, we should get a linear
        # EFS: relationship
        # EFS: between airmass, sfu, and sky brightness.

        # mag/arcsec^2 -> flux from 1 arcsec^2, in maggies (1 maggy = flux of a
        # magnitude-0 source). Needed because light adds as flux, whereas
        # magnitudes are logarithms and do not add. [m] is the selection mask.
        skyflux = 10.**(-sky[m]/2.5)
        # The same exposures from the other inputs, in the same order.
        ccdsm = ccds[m]
        sfum = sfu[m]
        # Typical sky level; sets the scale of the residuals in chi().
        medsky = np.median(skyflux)
        depole = dfromeclipticpole(ccdsm['ra'], ccdsm['dec'])

        def chi(param):
            """!
            @brief Residuals for least_squares: (data - model) / (0.1 * median sky).

            @details One value per selected exposure. The divisor 0.1*medsky
            is 10% of the median sky flux, so the result is the difference
            counted in steps of that size. Example with medsky = 3.0: one step
            is 0.3. If the data are 3.8 and the model 3.5, the difference is
            0.3 = one step, so the residual is +1 (data brighter than model).
            If the data are 2.9, it is (2.9-3.5)/0.3 = -2 (data fainter).
            The data come from the enclosing sky_fit() (skyflux, ccdsm, ...),
            so the parameters are the only argument, as least_squares needs.

            @param param  Trial parameter vector.
            @return Array of residuals.
            """
            modsky = model(param, ccdsm, sfum, depole, nfourier=nfourier)
            return (skyflux - modsky)/(0.1*medsky)

        from scipy.optimize import least_squares
        # Start from a constant sky at the median level.
        # [a, b] + [c]*n joins lists: 4 starting values, then nfourier zeros.
        guess = [medsky, 0, 0, 0] + [0]*nfourier
        # Change the parameters until the total misfit is smallest. soft_l1
        # (the pseudo-Huber loss) limits the influence of residuals much
        # larger than 1, so a few odd exposures cannot pull the fit.
        res = least_squares(chi, guess, loss='soft_l1')
        # Evaluate the best-fit model for every exposure in this filter.
        # (m is now a different, wider selection than the one fitted above.)
        m = ccds['filter'] == filter
        depole = dfromeclipticpole(ccds['ra'][m], ccds['dec'][m])
        modelsky[m] = model(res.x, ccds[m], sfu[m], depole)
        out.append(res)
    # Predicted flux -> mag/arcsec^2, to compare directly with sky.
    return out, -2.5*np.log10(modelsky)


def dfromeclipticpole(ra, dec):
    """!
    @brief Normalised angular distance from the nearest ecliptic pole.

    @details Computed as (90 - |beta|) / 90, where beta is the ecliptic
    latitude: 0 at an ecliptic pole, 1 on the ecliptic. Used as a simple
    proxy for zodiacal-light brightness.

    Ecliptic latitude is the angle between the direction of the field and the
    plane of the Earth's orbit (the ecliptic). It depends only on RA and Dec,
    so a given field always has the same value.

    Examples: beta = +30 and beta = -30 both give (90-30)/90 = 0.67;
    beta = 0 (on the ecliptic) gives 1; beta = -90 (south pole) gives 0.

    @param ra   Right ascension (deg).
    @param dec  Declination (deg).
    @return Array of values in [0, 1].
    """
    from astropy.coordinates import SkyCoord
    from astropy import units as u
    # u.deg states that the numbers are degrees.
    coord = SkyCoord(ra=ra*u.deg, dec=dec*u.deg)
    # Equatorial -> ecliptic coordinates; take the latitude, in degrees.
    beta = coord.barycentricmeanecliptic.lat.to(u.deg).value
    # 90-|beta| is the angle to the nearer pole; /90 scales it to 0-1.
    dfromeclipticpole = (90-np.abs(beta))/90
    return dfromeclipticpole


def sky_fit_one_bootstrap(ccds, sky, sfu, moonalt, filters='ugriz'):
    """!
    @brief Run sky_fit() once on a month-block bootstrap resample.

    @details Exposures are grouped into consecutive 30-day blocks from the
    first exposure. As many blocks as exist are drawn with replacement, and
    all exposures in the drawn blocks are refitted. Resampling whole months
    keeps correlated exposures (same nights, same season) together.

    Example with 5 months, numbered 0-4. A draw might be [3, 0, 3, 4, 1].
    The new data set then has all the exposures of month 3 twice, those of
    months 0, 1 and 4 once, and none from month 2. The same model is fitted
    to it, giving slightly different parameters. Repeating this many times
    (sky_fit_bootstraps()) shows how much the parameters depend on which
    months happened to be observed.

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
    # Days since the first exposure.
    days = ccds['mjd_obs'] - np.min(ccds['mjd_obs'])
    # Block number of each exposure: 0 for days 0-29, 1 for days 30-59, ...
    # ('i4' = integer, so the fraction is dropped).
    monthind = (days / 30).astype('i4')
    nmonth = np.max(monthind)+1
    # Draw nmonth block numbers at random, from 0 to nmonth-1; repeats are
    # allowed. np.random.rand gives numbers from 0 up to (not including) 1.
    monthstouse = (np.random.rand(nmonth)*nmonth).astype('i4')
    newind = []
    for month in monthstouse:
        # Row numbers of all the exposures in this block.
        newind.append(np.flatnonzero(monthind == month))
    # Join the lists of row numbers into one array. Rows of a block drawn
    # twice appear twice.
    newind = np.concatenate(newind)
    # Apply the same row numbers to all four inputs, so they stay matched.
    return sky_fit(ccds[newind], sky[newind], sfu[newind], moonalt[newind],
                   filters=filters)


def sky_fit_bootstraps(ccds, sky, sfu, moonalt, nbootstrap=10,
                       filters='ugriz'):
    """!
    @brief Repeat sky_fit_one_bootstrap() @p nbootstrap times.

    @details Each repetition draws its own random set of months. The spread
    of the fitted parameters among the repetitions is the error bar; see
    print_bootstrap_results().

    @param ccds        Exposure table.
    @param sky         Sky brightness (mag/arcsec^2).
    @param sfu         F10.7 (sfu).
    @param moonalt     Moon altitude (deg).
    @param nbootstrap  Number of bootstrap realisations.
    @param filters     Filters to fit.
    @return List of sky_fit() outputs, one per realisation. With the result
            in @c res, the parameters are res[r][0][k].x:
            - r   realisation, 0 to nbootstrap-1,
            - [0] the list of fit results (1 would be the predicted sky),
            - k   filter, in the order fitted.

    @note A standard deviation from only 10 realisations (the default) is
          itself uncertain by about 24% (1/sqrt(2*(10-1))), if the parameters
          scatter normally.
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

    Layout of one block (made-up values):
    @verbatim
        r:  2.50 +  0.75*(X-1) +  0.60*(SFU-70)/100     <- means
            0.05    0.04          0.06                  <- error bars
    @endverbatim

    @param res      Output of sky_fit_bootstraps().
    @param filters  Filter labels, in the order they were fitted. If None,
                    assume 'ugriz' when 5 filters were fitted, else 'grz'.

    @note Only the constant, airmass and solar terms are printed.
    @warning The labels are assumed, not read from the fits. With DR11, which
             includes i band, 4 filters (griz) would be fitted and the first
             three labelled 'grz', so i would be printed as z. Pass
             @p filters='griz' in that case.
    """
    # res[0] = first realisation; res[0][0] = its list of fits, one per filter.
    nfilter = len(res[0][0])
    if filters is None:
        if nfilter == 5:
            filter = 'ugriz'
        else:
            filter = 'grz'
    else:
        filter = filters
    for i, f in enumerate(filter):
        # One row per realisation, one column per parameter.
        param = np.array([r[0][i].x for r in res])
        # Solar coefficient per 100 sfu; maggies -> nanomaggies.
        # ([:, 2] is column 2, the solar coefficient, for all realisations.)
        param[:, 2] *= 100
        param /= 1e-9
        # axis=0: over the realisations, giving one value per parameter.
        parammn = np.mean(param, axis=0)
        paramstd = np.std(param, axis=0)
        # Normalise each realisation by its own constant (dark-sky) term.
        # [:, None] turns the column into a (realisations x 1) array, so that
        # every row is divided by its own constant.
        param2 = param / param[:, 0][:, None]
        paramstd2 = np.std(param2, axis=0)
        parammn2 = np.mean(param2, axis=0)
        # Blanks as wide as the label "f: ", to align the second line.
        spacestr = ' '*(len(f)+2)
        # {value:5.2f} prints 5 characters wide with 2 decimal places.
        # Block 1: absolute values.
        print(f'{f}: {parammn[0]:5.2f} + '
              f'{parammn[1]:5.2f}*(X-1) + {parammn[2]:5.2f}*(SFU-70)/100')
        print(spacestr + f'{paramstd[0]:5.2f}   ' +
              f'{paramstd[1]:5.2f}         {paramstd[2]:5.2f}')

        # Block 2: divided by the constant, so its first value is 1 +- 0.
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

    A component is drawn by setting all the other parameters to zero and
    evaluating model() again. Because the model is a sum, the components add
    up to the full model.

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
    # Time axis: days since the first exposure.
    startmjd = np.min(ccds['mjd_obs'])
    # Data. 10**(-0.4*sky) is the flux in maggies/arcsec^2, and *10**9 turns
    # it into nanomaggies/arcsec^2.
    util_efs.scatterplot(ccds['mjd_obs'] - startmjd, 10.**(-0.4*sky)*10**9,
                         xbin=60, ybin=0.1, yrange=yrange, nograyscale=True,
                         steps=False)
    depole = dfromeclipticpole(ccds['ra'], ccds['dec'])
    # Full model, in maggies/arcsec^2, drawn in red.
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
        # jj = 0, 1, ..., 7: the position of each parameter.
        jj = np.arange(len(modelparam))
        # keep is True for the parameters of this component. Multiplying by
        # it keeps those and sets the others to zero (True = 1, False = 0).
        keep = jj == i if i <= 3 else jj >= i
        tmodel = model(np.array(modelparam)*keep, ccds, sfu, depole,
                       nfourier=4)
        # s lists the rows in time order, so that the line is drawn from
        # left to right.
        s = np.argsort(ccds['mjd_obs'])
        p.plot(ccds['mjd_obs'][s]-startmjd, tmodel[s]*10**9, label=labels[i])
    p.legend(loc='upper right')
