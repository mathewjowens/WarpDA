"""Revise a WSA solar wind map with the last 27 days of OMNI data (warpDA: spherical map warp).

    python warp_forecast.py 2024-06-15            # analysis time 00:00 UTC on that date
    python warp_forecast.py 2024-06-15T12:00 --out results

What it does
  1. WSA prior: the latest GONG-z WSA speed map (vel_*.fits, 21.5 Rs) issued at or before the analysis
     time, from CCMC's ISWA data tree (WSA 6, then 5.4, then 5.X). Files are kept in
     <data>/WSA/WSA_CCMC/<version>/ and reused; if CCMC cannot be reached the latest local file is used.
  2. OMNI: hourly OMNI2 (SPDF omni_cdaweb/hourly), the 27.27 days before the analysis time. Files are
     kept in <data>/OMNI2_CDF/<year>/. Speed V; polarity = sign of B on a 45-degree Parker spiral from
     BX_GSE, BY_GSE, hours within 30 degrees of perpendicular to the spiral dropped, then a 24-h running
     mean before binning. Optionally ICME intervals are blanked (--icme-list, Richardson & Cane CSV).
  3. Warp: warpDA (warpDA.py) with spherical geometry (rotation about the solar axis plus tangent displacements
     followed along great circles, great-circle HCS distance and taper), latitude taper adapted to the
     prior's ecliptic speed gradient, age-dependent observation errors - the configuration tested on
     2008-2021 OMNI/STEREO-A data (STEREO-A speed RMSE 87 vs 112 km/s for the WSA prior).
  4. Output in --out (default ./warp_forecast_output):
       warp_<analysis>.fits  revised map, Carrington longitude bin centres (CARRLONG = 0):
                             plane 0 warped Br, plane 1 warped speed calibrated to 1 AU as in WSA files,
                             plane 2 warped speed at 21.5 Rs (as used in the analysis), plane 3 spread of
                             the speed (km/s, from the parameter uncertainty), plane 4 prior speed (1 AU).
                             Readable with warpDA.read_wsa_maps (planes 0 and 1).
       warp_<analysis>.png   prior and revised maps with the OMNI track; speed and polarity at OMNI.
       warp_<analysis>.csv   OMNI series: observed, prior and revised speed and polarity.

<data> is $WARPDA_DATA (or $BRAVDA_DATA), else ~/Dropbox/Data if it exists, else ./data. Requires numpy, scipy, astropy, sunpy, cdflib, matplotlib and
warpDA.py alongside this file. OMNI2 hourly lags real time by weeks to months; the script stops
if less than half the window has OMNI speeds.
"""
import argparse
from html.parser import HTMLParser
import os
from pathlib import Path
import re
import sys
import urllib.request
import warnings

import astropy.units as u
from astropy.io import fits
from astropy.time import Time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from warpDA import PERIOD_DAYS, WarpSettings, deaccelerate_wsa_speeds, earth_track, read_wsa_maps, warpDA

DATA = Path(os.environ.get('WARPDA_DATA') or os.environ.get('BRAVDA_DATA') or
            (Path.home() / 'Dropbox' / 'Data' if (Path.home() / 'Dropbox' / 'Data').is_dir() else Path('data')))
ISWA = 'https://iswa.gsfc.nasa.gov/iswa_data_tree/model/solar/{version}/R21.5/WSA_VEL/GONG_Z/{year:04d}/{month:02d}/'
WSA_VERSIONS = ('WSA6', 'WSA5.4', 'WSA5.X')          # newest first
SPDF = 'https://spdf.gsfc.nasa.gov/pub/data/omni/omni_cdaweb/hourly/{year:04d}/'
PARKER = np.deg2rad(45.0)
MIN_ALIGN = 0.5          # |cos| between B and the spiral below this: polarity not used
SETTINGS = WarpSettings(n_spread_samples=100)     # defaults: spherical warp, adaptive taper, 24-h polarity smoothing
WSA_NAME = re.compile(r'vel_(\d{12})R000_gong_?z\.fits')
OMNI_NAME = re.compile(r'omni2_h0_mrg1hr_(\d{8})_v(\d+)\.cdf')


# ---------------------------------------------------------------- downloads
class _Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == 'a':
            self.links += [v for k, v in attrs if k == 'href' and v]


def _listing(url, timeout=30):
    """File names linked from a directory index, or None if the server cannot be reached."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            parser = _Links()
            parser.feed(r.read().decode('utf-8', 'replace'))
        return [Path(link).name for link in parser.links]
    except Exception:
        return None


def _download(url, path, timeout=120):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.part')
    with urllib.request.urlopen(url, timeout=timeout) as r, open(tmp, 'wb') as f:
        f.write(r.read())
    tmp.replace(path)
    return path


def _wsa_time(name):
    return Time.strptime(WSA_NAME.match(name).group(1), '%Y%m%d%H%M')


def find_wsa(analysis, max_age_days=7.0):
    """Path of the latest GONG-z WSA map issued at or before the analysis time (downloaded if needed)."""
    months = sorted({(t.datetime.year, t.datetime.month) for t in (analysis, analysis - 20 * u.day)})
    remote = []
    for version in WSA_VERSIONS:
        for year, month in months:
            url = ISWA.format(version=version, year=year, month=month)
            names = _listing(url) or []
            remote += [(_wsa_time(n), version, url + n) for n in set(names) if WSA_NAME.match(n)]
        if any(t <= analysis for t, _, _ in remote):
            break                      # the newest version that covers the date
    remote = [r for r in remote if r[0] <= analysis]
    local = [(_wsa_time(f.name), f.parent.name, f) for v in WSA_VERSIONS
             for f in (DATA / 'WSA' / 'WSA_CCMC' / v).glob('vel_*.fits') if WSA_NAME.match(f.name)]
    local = [r for r in local if r[0] <= analysis]
    if remote:
        t, version, url = max(remote, key=lambda r: r[0])
        path = DATA / 'WSA' / 'WSA_CCMC' / version / Path(url).name
        if not path.exists():
            print(f'downloading {url}')
            _download(url, path)
    elif local:
        t, version, path = max(local, key=lambda r: r[0])
        warnings.warn('CCMC not reachable: using the latest local WSA map.')
    else:
        raise RuntimeError('No WSA map found at CCMC or locally before the analysis time.')
    age = (analysis - t).to_value(u.day)
    if age > max_age_days:
        warnings.warn(f'The WSA map is {age:.1f} days older than the analysis time.')
    return path, version, t


def find_omni(analysis):
    """Local paths of the OMNI2 hourly CDFs covering the 27-day window (downloaded if needed)."""
    start = analysis - PERIOD_DAYS * u.day
    years = range(start.datetime.year, analysis.datetime.year + 1)
    paths = []
    for year in years:
        folder = DATA / 'OMNI2_CDF' / str(year)
        names = _listing(SPDF.format(year=year))
        if names:                                   # newest version of each half-year file
            best = {}
            for n in names:
                m = OMNI_NAME.match(n)
                if m and (m.group(1) not in best or int(m.group(2)) > int(OMNI_NAME.match(best[m.group(1)]).group(2))):
                    best[m.group(1)] = n
            for n in best.values():
                if not (folder / n).exists():
                    print(f'downloading {SPDF.format(year=year) + n}')
                    _download(SPDF.format(year=year) + n, folder / n)
        paths += sorted(folder.glob('omni2_h0_mrg1hr_*.cdf'))
    return paths


# ---------------------------------------------------------------- data
def read_omni(paths, analysis, icme_list=None):
    """Hourly speed and polarity in the window: (times, speed, polarity), NaN where missing."""
    import cdflib
    start = analysis.mjd - PERIOD_DAYS
    mjd, v, bx, by = [], [], [], []
    for p in paths:
        c = cdflib.CDF(str(p))
        t = Time(cdflib.cdfepoch.to_datetime(c.varget('Epoch'))).mjd
        keep = (t > start) & (t < analysis.mjd)
        mjd.append(t[keep])
        for out, name in ((v, 'V'), (bx, 'BX_GSE'), (by, 'BY_GSE')):
            x = np.asarray(c.varget(name), float)[keep]
            x[np.abs(x) >= 999] = np.nan
            out.append(x)
    if not mjd:
        raise RuntimeError('No OMNI files for the window.')
    mjd, v, bx, by = (np.concatenate(x) for x in (mjd, v, bx, by))
    order = np.argsort(mjd)
    mjd, v, bx, by = mjd[order], v[order], bx[order], by[order]
    proj = -bx * np.cos(PARKER) + by * np.sin(PARKER)
    pol = np.sign(proj)
    pol[~(np.abs(proj) >= MIN_ALIGN * np.hypot(bx, by))] = np.nan
    if icme_list:
        for a, b in read_icmes(icme_list):
            bad = (mjd >= a) & (mjd <= b)
            v[bad], pol[bad] = np.nan, np.nan
    coverage = np.isfinite(v).sum() / (PERIOD_DAYS * 24)
    if coverage < 0.5:
        raise RuntimeError(f'OMNI speeds cover only {100 * coverage:.0f}% of the window '
                           f'(OMNI2 hourly lags real time; try an earlier date).')
    return Time(mjd, format='mjd'), v, pol


def read_icmes(path):
    """Richardson & Cane ICME list (CSV export): (start, end) MJD pairs."""
    out = []
    for line in open(path, encoding='latin-1'):
        parts = line.split(',')
        try:
            out.append((Time.strptime(parts[1].strip(), '%Y/%m/%d %H%M').mjd,
                        Time.strptime(parts[2].strip(), '%Y/%m/%d %H%M').mjd))
        except (ValueError, IndexError):
            continue
    return out


def calibration_factor():
    """Ratio of 1-AU-calibrated to 21.5-Rs speed in the WSA residual-acceleration law (a constant)."""
    v = np.full((1, 1), 400.0) * u.km / u.s
    return float((v / deaccelerate_wsa_speeds(v, 0.1 * u.AU)).value[0, 0])


# ---------------------------------------------------------------- outputs
def write_fits(path, result, v1_prior, br_header, analysis, wsa_path, wsa_time, factor):
    lon, lat = result.longitude.to_value(u.deg), result.latitude.to_value(u.deg)
    v_inner = result.speed_map.to_value(u.km / u.s)
    planes = np.array([result.polarity_map, v_inner * factor, v_inner,
                       result.spread_map.to_value(u.km / u.s), v1_prior], dtype=np.float32)
    h = fits.Header()
    h['GRID'] = (float(lon[1] - lon[0]), 'grid step (deg)')
    h['CARRLONG'] = (0.0, 'first bin edge: map in Carrington longitude')
    h['OBSJUL'] = (wsa_time.jd, 'issue time of the prior WSA map (JD)')
    h['ANALJUL'] = (analysis.jd, 'analysis time: OMNI used up to here (JD)')
    h['ANALYSIS'] = analysis.isot
    h['PRIORMAP'] = wsa_path.name
    h['METHOD'] = 'warpDA spherical warp, OMNI speed + polarity'
    for k, text in enumerate(['warped Br (prior units)', 'warped speed, 1-AU calibration (km/s)',
                              'warped speed at 21.5 Rs (km/s)', 'speed spread (km/s)',
                              'prior speed, 1-AU calibration (km/s)']):
        h[f'PLANE{k}'] = text[:68]
    h['LAT0'] = (float(lat[0]), 'first latitude bin centre (deg)')
    h['UNITS'] = br_header.get('UNITS', '') if br_header is not None else ''
    fits.PrimaryHDU(planes, header=h).writeto(path, overwrite=True)


def write_csv(path, result):
    tr = result.tracks[0]
    t = Time(np.asarray(tr['times']), format='mjd')
    tp = Time(np.asarray(tr['polarity_times']), format='mjd')
    with open(path, 'w') as f:
        f.write('time,observed_speed,prior_speed,revised_speed\n')
        for row in zip(t.isot, tr['observed'], tr['prior'], tr['posterior']):
            f.write('{},{:.1f},{:.1f},{:.1f}\n'.format(*row))
        f.write('\ntime,observed_polarity_24h,prior_polarity,revised_polarity\n')
        for row in zip(tp.isot, tr['polarity_observed'], tr['polarity_prior'], tr['polarity_posterior']):
            f.write('{},{:.2f},{:.2f},{:.2f}\n'.format(*row))


def plot(path, result, analysis, wsa_name):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    lon, lat = result.longitude.to_value(u.deg), result.latitude.to_value(u.deg)
    tr = result.tracks[0]
    plt.rcParams.update({'font.size': 14})
    fig = plt.figure(figsize=(16, 13))
    grid = fig.add_gridspec(3, 2, height_ratios=[1.6, 1, 0.6], hspace=0.35, wspace=0.12)
    for col, (title, v, br) in enumerate((('Prior: ' + wsa_name, result.prior_speed_map, result.prior_polarity_map),
                                          ('Revised', result.speed_map, result.polarity_map))):
        ax = fig.add_subplot(grid[0, col])
        mesh = ax.pcolormesh(lon, lat, v.to_value(u.km / u.s), vmin=250, vmax=700, cmap='viridis', shading='auto')
        ax.contour(lon, lat, br, [0], colors='w', linewidths=1.5)
        o = np.argsort(tr['state_longitude'].to_value(u.deg))
        ax.plot(tr['state_longitude'].to_value(u.deg)[o], tr['latitude'].to_value(u.deg)[o], 'r-', lw=1.5)
        ax.set_title(title, fontsize=14)
        ax.set_xlabel('Carrington longitude (°)')
        ax.set_ylim(-90, 90)
        ax.set_yticks([-60, -30, 0, 30, 60])
        if col == 0:
            ax.set_ylabel('Latitude (°)')
    fig.colorbar(mesh, ax=fig.axes[:2], label='Speed at 21.5 Rs (km/s)', shrink=0.8, pad=0.01)
    days = lambda times: np.asarray(times) - analysis.mjd
    ax = fig.add_subplot(grid[1, :])
    ax.plot(days(tr['times']), tr['observed'], 'k.', ms=4, label='OMNI')
    ax.plot(days(tr['times']), tr['prior'], color='0.55', lw=2, label='prior')
    ax.plot(days(tr['times']), tr['posterior'], 'r', lw=2, label='revised')
    ax.set_ylabel('Speed at OMNI (km/s)')
    ax.legend(frameon=False, ncol=3, loc='upper left')
    ax.set_xlim(-PERIOD_DAYS, 0)
    ax = fig.add_subplot(grid[2, :], sharex=ax)
    ax.plot(days(tr['polarity_times']), tr['polarity_observed'], 'k.', ms=4)
    ax.plot(days(tr['polarity_times']), tr['polarity_prior'], color='0.55', lw=2)
    ax.plot(days(tr['polarity_times']), tr['polarity_posterior'], 'r', lw=2)
    ax.set_ylabel('Bpol')
    ax.set_ylim(-1.3, 1.3)
    ax.set_xlabel(f'Days before {analysis.isot[:16]} UTC')
    fig.savefig(path, dpi=100, bbox_inches='tight')
    plt.close(fig)


# ---------------------------------------------------------------- main
def run(analysis, out_dir, icme_list=None):
    analysis = Time(analysis)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wsa_path, version, wsa_time = find_wsa(analysis)
    print(f'prior: {version} {wsa_path.name} (issued {wsa_time.isot[:16]})')
    v1, br, lon, lat, _ = read_wsa_maps(wsa_path)
    with fits.open(wsa_path) as h:
        header = h[0].header
    v_inner = deaccelerate_wsa_speeds(v1, 0.1 * u.AU)
    times, speed, polarity = read_omni(find_omni(analysis), analysis, icme_list)
    print(f'OMNI: {np.isfinite(speed).sum()} hourly speeds, {np.isfinite(polarity).sum()} polarity hours')
    track = earth_track(analysis, times, speed, polarity=(times, polarity), name='OMNI')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        result = warpDA(analysis, [track], v_inner, br, lon, lat, settings=SETTINGS)
    tr = result.tracks[0]
    rmse = lambda x: float(np.sqrt(np.nanmean((np.asarray(x) - np.asarray(tr['observed']))**2)))
    print(f'OMNI speed RMSE: prior {rmse(tr["prior"]):.0f} km/s, revised {rmse(tr["posterior"]):.0f} km/s')
    stem = out_dir / f'warp_{analysis.strftime("%Y%m%dT%H%M")}'
    write_fits(stem.with_suffix('.fits'), result, v1.to_value(u.km / u.s), header, analysis, wsa_path, wsa_time,
               calibration_factor())
    write_csv(stem.with_suffix('.csv'), result)
    plot(stem.with_suffix('.png'), result, analysis, f'{version} {wsa_time.isot[:16]}')
    print(f'wrote {stem}.fits, .png, .csv')
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('analysis', help='analysis time (UTC), e.g. 2024-06-15 or 2024-06-15T12:00')
    p.add_argument('--out', default='warp_forecast_output', help='output folder')
    p.add_argument('--icme-list', default=None, help='Richardson & Cane ICME CSV: blank ICME intervals in OMNI')
    a = p.parse_args(argv)
    run(a.analysis, a.out, a.icme_list)


if __name__ == '__main__':
    main()
