import numpy as np
from astropy.io import fits, ascii
from astropy.time import Time
import ephem
import scipy.signal


def parker_to_ccds(fnames):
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
        mjd = Time((psky['TAI-BEG']+psky['TAI-END'])/60/60/24/2,
                   format='mjd', scale='tai').mjd
        out['mjd_obs'][i:j] = mjd
        out['airmass'][i:j] = psky['AIRMASS']
        altaz = util_efs.rdllmjd2altaz(psky['RA'], psky['DEC'],
                                       32.779595, -105.820327, mjd,
                                       precess=False)
        airmass2 = util_efs.alt2airmass(altaz[0])
        out['airmass2'][i:j] = airmass2
        # convert to per DECam pixel units
        out['ccdskycounts'][i:j] = psky['SKY']*0.262**2/np.pi
        # convert from /A to /Hz
        # multiply by dlambda/dv = lambda / nu = lambda^2/c
        # c = 3e17 nm/s
        out['ccdskycounts'][i:j] *= 1e-17*(psky['WAVE']*10)**2/(3e18)
        # now do the gymnastics from erg/cm^2/s/Hz to nMgy
        out['ccdskycounts'][i:j] *= 1e23 * 1e9 / 3631.
        out['filter'][i:j] = str(psky['WAVE'][0])
        out['ccdzpt'][i:j] = 22.5
        out['ccd_cuts'][i:j] = psky['PHOTO'] != 1
        out['skyrms'][i:j] = 1e-9
        out['ra'][i:j] = psky['RA']
        out['dec'][i:j] = psky['DEC']
        startind += len(psky)
    return out


def sdss_flist_to_ccds(flist):
    import util_efs
    out = np.zeros(len(flist)*5, dtype=[
        ('mjd_obs', 'f8'), ('airmass', 'f4'), ('ccdskycounts', 'f4'),
        ('filter', 'U1'), ('ccdzpt', 'f4'), ('ccd_cuts', 'i8'),
        ('skyrms', 'f4'), ('ra', 'f8'), ('dec', 'f8'), ('camcol', 'i4')])
    nfilter = flist['TAI'].shape[1]
    mjd = Time(flist['TAI']/(24*60*60), format='mjd', scale='tai').mjd
    filters = 'ugriz'
    for i in range(5):
        # eyeballed from Google Maps!
        altaz = util_efs.rdllmjd2altaz(flist['RA'], flist['DEC'],
                                       32.779595, -105.820327, mjd[:, i],
                                       precess=False)
        airmass = util_efs.alt2airmass(altaz[0])
        out['mjd_obs'][i::nfilter] = mjd[:, i]
        out['airmass'][i::nfilter] = airmass
        out['ccdskycounts'][i::nfilter] = flist['skyflux'][:, i]*0.262**2
        out['ccd_cuts'][i::nfilter] = flist['score'] < 0.6
        out['filter'][i::nfilter] = filters[i]
        out['ra'][i::nfilter] = flist['RA']
        out['dec'][i::nfilter] = flist['DEC']
        out['camcol'][i::nfilter] = flist['camcol']
    out['ccdzpt'] = 22.5
    out['skyrms'] = 1e-9
    return out


def sfu_data(sdss=False, lagdays=0, smoothsfu=0, ccds=None):
    if ccds is None:
        if sdss:
            flist = fits.getdata(
                '/global/u1/s/schlafly/desi/margin/dat/window_flist.fits')
            ccds = sdss_flist_to_ccds(flist)
        else:
            ccds = fits.getdata(
                '/global/cfs/cdirs/cosmo/data/legacysurvey/dr9/'
                'survey-ccds-decam-dr9.kd.fits')
            ccds = ccds[ccds['ccdname'] == 'N4']
    sfu = ascii.read(
        '/global/cfs/cdirs/desi/users/djschleg/penticton_radio_flux.csv')
    sfumjd = Time(sfu['jd'], format='jd').mjd
    sfuflux = sfu['corrflux']
    sfuflux = scipy.signal.medfilt(sfuflux, 5)
    # get rid of rare single measurement outliers
    if smoothsfu > 0:
        nday = np.max(sfumjd) - np.min(sfumjd)
        xx = np.linspace(np.min(sfumjd), np.max(sfumjd), int(nday)*10)
        sfuflux = np.interp(xx, sfumjd, sfuflux)
        from scipy.ndimage import gaussian_filter
        sfuflux = gaussian_filter(sfuflux, smoothsfu)
        sfumjd = xx
    decamsfu = np.interp(ccds['mjd_obs']-lagdays, sfumjd, sfuflux)
    sky = (
        -2.5*np.log10(ccds['ccdskycounts']/0.262**2) +
        ccds['ccdzpt'])
    return ccds, decamsfu, sky


def get_moon_alt(ccds, sdss=False):
    moon = ephem.Moon()
    tel = ephem.Observer()
    if not sdss:
        tel.lat = np.radians(-30.271)
        tel.lon = np.radians(-71.088)
        tel.elevation = 2207
    else:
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
        # claim is that for these observations, we should get a linear
        # relationship
        # between airmass, sfu, and sky brightness.

        skyflux = 10.**(-sky[m]/2.5)
        ccdsm = ccds[m]
        sfum = sfu[m]
        medsky = np.median(skyflux)
        depole = dfromeclipticpole(ccdsm['ra'], ccdsm['dec'])

        def chi(param):
            modsky = model(param, ccdsm, sfum, depole, nfourier=nfourier)
            return (skyflux - modsky)/(0.1*medsky)

        from scipy.optimize import least_squares
        guess = [medsky, 0, 0, 0] + [0]*nfourier
        res = least_squares(chi, guess, loss='soft_l1')
        m = ccds['filter'] == filter
        depole = dfromeclipticpole(ccds['ra'][m], ccds['dec'][m])
        modelsky[m] = model(res.x, ccds[m], sfu[m], depole)
        out.append(res)
    return out, -2.5*np.log10(modelsky)


def dfromeclipticpole(ra, dec):
    from astropy.coordinates import SkyCoord
    from astropy import units as u
    coord = SkyCoord(ra=ra*u.deg, dec=dec*u.deg)
    beta = coord.barycentricmeanecliptic.lat.to(u.deg).value
    dfromeclipticpole = (90-np.abs(beta))/90
    return dfromeclipticpole


def sky_fit_one_bootstrap(ccds, sky, sfu, moonalt, filters='ugriz'):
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
    return [sky_fit_one_bootstrap(ccds, sky, sfu, moonalt, filters=filters)
            for i in range(nbootstrap)]


def print_bootstrap_results(res, filters=None):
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
        param[:, 2] *= 100
        param /= 1e-9
        parammn = np.mean(param, axis=0)
        paramstd = np.std(param, axis=0)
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
    # want a data plot
    # want a model plot overlaid
    # maybe want a residual plot
    # want the components of the model?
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
    for i in range(nparam):
        jj = np.arange(len(modelparam))
        keep = jj == i if i <= 3 else jj >= i
        tmodel = model(np.array(modelparam)*keep, ccds, sfu, depole,
                       nfourier=4)
        s = np.argsort(ccds['mjd_obs'])
        p.plot(ccds['mjd_obs'][s]-startmjd, tmodel[s]*10**9, label=labels[i])
    p.legend(loc='upper right')
