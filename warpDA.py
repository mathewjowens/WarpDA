"""warpDA: revise a WSA map by deforming it on the sphere to fit in situ speed and polarity.

Standalone: numpy, scipy, astropy and sunpy only (no BRaVDA, HUXt or SURF imports).

The analysis finds a smooth deformation w of the sphere and a monotone speed remap g:

    V'(x)  = g(V(w(x)))        Br'(x) = Br(w(x))

so every point of the revised map is a (speed, polarity) pair taken from the WSA map, the WSA
relation between V and the heliospheric current sheet (HCS) is kept, and stream boundaries are not
blurred.

Deformation of output point x = (lat, lon), with taper weight t(x) (below):
    displacement (north, east) = t(x) [lat stretch + dlat(lon), dlon(lon)]  (great-circle radians)
        dlat(lon) = lat_shift + sum_k a_k cos k lon + b_k sin k lon
        dlon(lon) = lon_shift + sum_k c_k cos k lon + d_k sin k lon
    The global longitude shift is applied as a rotation about the solar axis; the rest of the
    displacement is followed along great circles (it passes over the poles, no clipping).
Remap: g(v) = v_ref + exp(t log_scale) (v - v_ref) + t offset.

Taper: t(x) = max_j exp(-d_j(x)^2 / 2 L^2), d_j the great-circle distance from the path of spacecraft
j through the map, so away from the spacecraft the map returns to WSA. L and the latitude prior widths
are set from the prior map's speed gradient near the ecliptic (about 8 deg and tight priors when the
slow band is narrow, at solar minimum; about 16 deg and wide priors at solar maximum). Tapered latitude
shifts saturate below the size at which the map would fold.

Observations: each spacecraft track is propagated from 0.1 AU with a HUX (upwind) solar wind model
with HUXt/SURF residual acceleration (the forward model of BRaVDA; BRaVDA's own assimilation is not
used). Speeds
are compared at the spacecraft; in situ polarity (sign of Br on the Parker spiral, smoothed) is
compared with tanh(d / 5 deg), d the signed great-circle distance from the map's HCS, carried along
the HUX characteristics (not diffused by the upwind scheme). Errors grow with the age of the
information relative to the analysis time:
    R(age) = sigma0^2 + sigma_inf^2 (1 - exp(-age / tau)).

The ~21 parameters have independent Gaussian priors; the cost is minimised in normalised parameters
with a trust-region Gauss-Newton solver (finite differences, several starts). The Gauss-Newton Hessian
gives the posterior covariance, from which warps are sampled for a spread map.

    tracks = [earth_track(t_end, t, v, polarity=(t, sign_br))]
    result = warpDA(t_end, tracks, v_map, br_map, longitudes, latitudes)
    result.speed_map, result.polarity_map, result.spread_map

This is the configuration used by warp_forecast.py. It was derived from a research version in the
BRaVDA repository (rectangular geometry, learned priors, HCS crossing terms and other options that did
not improve the results are not included here).

Limitations: a deformation only rearranges structure present in the WSA map; it cannot create a
missing stream or remove a sector. The map is assumed steady over the 27-day window.
"""

from dataclasses import dataclass, replace
from functools import wraps
import warnings

import astropy.units as u
from astropy.coordinates import solar_system_ephemeris
from astropy.time import Time
from astropy.utils import iers
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from sunpy.coordinates import sun


PERIOD_DAYS = 27.2753                       # synodic rotation period (days)
OMEGA = 2 * np.pi / (25.38 * 86400)         # sidereal rotation rate (rad/s)
SOLAR_RADIUS_KM = u.solRad.to(u.km)


# ---------------------------------------------------------------- units, times and observations
def _offline(function):
    """Use bundled analytic ephemerides and avoid automatic IERS downloads."""
    @wraps(function)
    def call(*args, **kwargs):
        with iers.conf.set_temp('auto_download', False), solar_system_ephemeris.set('builtin'):
            return function(*args, **kwargs)
    return call


def _values(value, unit):
    return np.asarray(u.Quantity(value, unit).to_value(unit), dtype=float)


def _time(value):
    if not isinstance(value, Time) and np.asarray(value).dtype.kind in 'iuf':
        raise ValueError("Wrap numeric times in Time(..., format='mjd').")
    return Time(value).utc


@dataclass(frozen=True)
class SolarWindSeries:
    """Speed time series from one spacecraft; missing speeds may be NaN.

    radius (AU), latitude (rad) and longitude (rad, Earth-relative heliographic): representative
    position over the window; None: near-Earth defaults. uncertainty: speed error (km/s) or None.
    """

    time: object
    speed: object
    radius: object = None
    latitude: object = None
    longitude: object = None
    uncertainty: object = None
    name: str = 'Earth'


def deaccelerate_wsa_speeds(speed_map, inner_radius=0.1 * u.AU, *, calibration_radius=215 * u.solRad,
                            alpha=0.15, acceleration_scale=50 * u.solRad, reference_radius=30 * u.solRad):
    """Remove WSA's residual-acceleration calibration (1 AU) down to an inner radius (HUXt/SURF law)."""
    speed = u.Quantity(speed_map, u.km / u.s)
    r_cal, r_inner = u.Quantity(calibration_radius).to(u.km), u.Quantity(inner_radius).to(u.km)
    r_h, r_ref = u.Quantity(acceleration_scale).to(u.km), u.Quantity(reference_radius).to(u.km)
    if not np.all(np.isfinite(speed.value) & (speed.value > 0)) or r_cal <= r_inner:
        raise ValueError('Require positive finite speeds and calibration_radius > inner_radius.')
    factor_cal = 1 + alpha * (1 - np.exp(-(r_cal - r_ref) / r_h))
    factor_inner = 1 + alpha * (1 - np.exp(-(r_inner - r_ref) / r_h))
    return (speed / factor_cal * factor_inner).to(u.km / u.s)


# ---------------------------------------------------------------- HUX forward model
class HUXWindow:
    """The 27.27-day window on a Carrington longitude grid and HUX propagation outwards from the inner
    radius (upwind scheme, radial step 1 solar radius to 240 solar radii, with HUXt/SURF residual
    acceleration: v -> v + c (v_east - v) / v + k_i v, k_i from alpha = 0.15, r_h = 50 Rs,
    r_ref = 30 Rs). State bin j is Carrington longitude state_longitude[j]; observation_times are the
    centres of the time bins, latest first.
    """

    def __init__(self, forecast_time, inner_radius, n_longitude=128, alpha=0.15):
        end_time = _time(forecast_time)
        rs = SOLAR_RADIUS_KM
        self.dr, self.r_h, self.r_ref, self.alpha = rs, 50 * rs, 30 * rs, alpha
        inner = float(_values(inner_radius, u.AU) * u.AU.to(u.km))
        self.radius = np.arange(inner, 240 * rs, rs)
        n = n_longitude
        grid = (np.arange(n) + 0.5) * 2 * np.pi / n
        phase = sun.L0(end_time).to_value(u.rad)
        self.end_mjd = float(end_time.mjd)
        self.start_mjd = self.end_mjd - PERIOD_DAYS
        self.centres = self.start_mjd + (np.arange(n) + 0.5) * PERIOD_DAYS / n
        self.observation_times = self.centres[::-1]
        self.state_longitude = (grid + phase) % (2 * np.pi)
        e0 = np.exp(-(self.radius[:-1] - self.r_ref) / self.r_h)
        e1 = np.exp(-(self.radius[:-1] + self.dr - self.r_ref) / self.r_h)
        self._growth = alpha * (e0 - e1) / (1 + alpha * (1 - e0))

    def forward(self, boundary):
        """Speed at every radius (rows) and longitude bin (columns) from the inner-boundary speeds."""
        n = len(boundary)
        field = np.empty((len(self.radius), n))
        field[0] = boundary
        c = self.dr * OMEGA / (2 * np.pi / n)
        for i, k in enumerate(self._growth):
            v = field[i]
            field[i + 1] = v + c * (np.roll(v, -1) - v) / v + k * v
        return field

    def bin_speeds(self, series):
        """Mean observed speed in each time bin (state order: latest first); NaN where none."""
        time = np.atleast_1d(_time(series.time).mjd)
        speed = _values(series.speed, u.km / u.s)
        if time.ndim != 1 or speed.shape != time.shape or not np.all(np.isfinite(time)):
            raise ValueError('Observation times and speeds must be equal-length 1-D arrays.')
        order = np.argsort(time, kind='stable')
        time, speed = time[order], speed[order]
        centres = self.centres
        half = (centres[1] - centres[0]) / 2
        edges = np.clip(np.r_[max(self.start_mjd, centres[0] - half), (centres[:-1] + centres[1:]) / 2,
                              min(self.end_mjd, centres[-1] + half)], self.start_mjd, self.end_mjd)
        bins = np.full(len(centres), np.nan)
        idx = np.searchsorted(time, edges)
        for i, (a, b) in enumerate(zip(idx[:-1], idx[1:])):
            good = speed[a:b]
            good = good[np.isfinite(good) & (good >= 0) & (good <= 5000)]
            if len(good):
                bins[i] = good.mean()
        return bins[::-1]


@dataclass(frozen=True)
class WarpSettings:
    """Prior widths, observation errors and solver controls (angles deg, speeds km/s, times days).

    lat_mode_deg and lon_mode_deg give the prior width of each Fourier order k = 1, 2, ... (cos and
    sin terms); their lengths set the number of modes.
    """

    lon_shift_deg: float = 10.0
    lat_shift_deg: float = 3.0
    stretch: float = 0.1
    lat_mode_deg: tuple = (10.0, 6.0, 4.0, 3.0)
    lon_mode_deg: tuple = (8.0, 6.0, 4.0, 3.0)
    offset: float = 100.0
    log_scale: float = 0.2
    # Age model fitted to STEREO-A minus corotated OMNI, 2007-2024, |dlat| < 2 deg:
    # s0 = 27, s = 52 km/s, tau = 10 days; an observation's error variance is s0^2 + 2 s^2 (1 - exp(-age/tau)).
    speed_sigma: object = 27.0        # sigma0 (km/s); None: track uncertainty or 10% of the prior speed
    age_sigma_inf: float = 74.0       # km/s = sqrt(2) x 52
    age_tau_days: float = 10.0
    polarity_sigma: float = 0.5
    polarity_sigma_inf: float = 0.5
    polarity_width_deg: float = 5.0   # predicted polarity = tanh(signed distance from the HCS / width)
    polarity_smooth_hours: float = 24.0   # running mean of observed polarity before binning (0: none)
    min_speed: float = 100.0
    n_starts: int = 5
    diff_step: float = 0.05           # finite-difference step, in prior standard deviations
    max_nfev: int = 200
    n_spread_samples: int = 200
    seed: int = 20000
    taper_deg: object = 10.0          # taper width (great-circle); None: no taper (replaced if adapt_to_map)
    taper_remap: bool = True          # also taper the speed remap away from the spacecraft
    adapt_to_map: bool = True         # taper width and latitude priors from the prior map's ecliptic gradient
    adapt_width_scale: float = 0.65   # multiplies the adapted taper width
    fold_limit: float = 1.2           # tapered latitude shifts saturate at fold_limit x taper width
    n_longitude: int = 128            # longitude bins of the 27.27-day window


@dataclass
class Track:
    """One spacecraft: speeds, position, latitude history, optional polarity.

    speed: SolarWindSeries with radius and Earth-relative (HGS) longitude.
    latitude: scalar (rad or Quantity), (times, latitudes), or callable(mjd) -> rad.
    polarity: None or (times, values), values the sign of radial Br (+1 outward) in [-1, 1].
    """

    speed: SolarWindSeries
    latitude: object
    polarity: object = None

    @property
    def name(self):
        return self.speed.name


@_offline
def earth_track(forecast_time, time, speed, *, polarity=None, uncertainty=None, name='OMNI'):
    """Near-Earth track: distance at the window midpoint, B0 at each observation time."""
    end = _time(forecast_time)
    midpoint = end - (PERIOD_DAYS / 2) * u.day
    series = SolarWindSeries(time=time, speed=speed, radius=sun.earth_distance(midpoint).to(u.AU),
                             latitude=sun.B0(midpoint).to(u.rad), longitude=0 * u.rad,
                             uncertainty=uncertainty, name=name)

    @_offline
    def b0(mjd):
        from astropy.time import Time
        return sun.B0(Time(mjd, format='mjd')).to_value(u.rad)

    return Track(series, b0, polarity)


def spacecraft_track(time, speed, radius, longitude, latitude, *, polarity=None, uncertainty=None,
                     name='spacecraft'):
    """Track at a representative radius and Earth-relative longitude; latitude may be (times, latitudes)."""
    lat_scalar = np.nanmean(_values(latitude[1], u.rad)) if isinstance(latitude, tuple) else latitude
    series = SolarWindSeries(time=time, speed=speed, radius=radius,
                             latitude=None if callable(lat_scalar) else lat_scalar,
                             longitude=longitude, uncertainty=uncertainty, name=name)
    return Track(series, latitude, polarity)


def _latitude_function(latitude):
    if callable(latitude):
        return latitude
    if isinstance(latitude, tuple):
        t = np.atleast_1d(_time(latitude[0]).mjd)
        lat = _values(latitude[1], u.rad)
        order = np.argsort(t)
        return lambda mjd: np.interp(mjd, t[order], lat[order])
    value = float(_values(latitude, u.rad))
    return lambda mjd: np.full(np.shape(mjd), value)


class MapSampler:
    """Bilinear interpolation, periodic in longitude, clamped in latitude."""

    def __init__(self, values, longitude, latitude):
        self.values = np.asarray(values, float)
        self.lon0, self.dlon = longitude[0], longitude[1] - longitude[0]
        self.lat0, self.dlat = latitude[0], latitude[1] - latitude[0]

    def __call__(self, lat, lon):
        nlat, nlon = self.values.shape
        fx = (np.asarray(lon) - self.lon0) / self.dlon
        i0 = np.floor(fx).astype(int)
        wx = fx - i0
        i0 %= nlon
        i1 = (i0 + 1) % nlon
        fy = np.clip((np.asarray(lat) - self.lat0) / self.dlat, 0, nlat - 1)
        j0 = np.minimum(np.floor(fy).astype(int), nlat - 2)
        wy = fy - j0
        v = self.values
        return ((1 - wy) * ((1 - wx) * v[j0, i0] + wx * v[j0, i1])
                + wy * ((1 - wx) * v[j0 + 1, i0] + wx * v[j0 + 1, i1]))


def _unit(lat, lon):
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def _angle(chord):
    return 2 * np.arcsin(np.clip(chord / 2, 0, 1))


def signed_distance(br, longitude, latitude):
    """Signed great-circle distance (deg) from the Br = 0 boundary: positive where Br > 0.

    The boundary is represented by the midpoints between neighbouring cells of opposite sign (latitude
    and longitude neighbours, periodic in longitude); distances to them by a k-d tree on unit vectors.
    """
    positive = np.asarray(br) > 0
    lon2, lat2 = np.meshgrid(longitude, latitude)
    xyz = _unit(lat2, lon2)
    east = positive != np.roll(positive, -1, axis=1)
    north = positive[:-1] != positive[1:]
    mids = np.concatenate([xyz[east] + np.roll(xyz, -1, axis=1)[east], xyz[:-1][north] + xyz[1:][north]])
    if not len(mids):
        return np.where(positive, 180.0, -180.0)
    mids /= np.linalg.norm(mids, axis=1, keepdims=True)
    chord, _ = cKDTree(mids).query(xyz.reshape(-1, 3))
    angle = np.rad2deg(_angle(chord)).reshape(positive.shape)
    return np.where(positive, angle, -angle)


def _periodic_interp(values, position):
    n = len(values)
    i0 = np.floor(position).astype(int)
    w = position - i0
    return (1 - w) * values[i0 % n] + w * values[(i0 + 1) % n]


class Warp:
    """Parameters (names, prior widths in internal units), deformation on the sphere, taper and remap."""

    taper = None          # (width rad, [(sorted track longitudes, track latitudes), ...], taper_remap)
    fold_limit = None     # saturation of tapered latitude shifts (rad)

    def __init__(self, settings, v_ref):
        s = settings
        names, sigma = ['lon_shift', 'lat_shift', 'stretch'], [s.lon_shift_deg, s.lat_shift_deg, None]
        for prefix, widths in (('lat', s.lat_mode_deg), ('lon', s.lon_mode_deg)):
            for k, width in enumerate(widths, 1):
                names += [f'{prefix}_cos{k}', f'{prefix}_sin{k}']
                sigma += [width, width]
        names += ['offset', 'log_scale']
        self.names = names
        self.angle = np.array([n not in ('stretch', 'offset', 'log_scale') for n in names])
        sig = np.array([np.deg2rad(x) if a else 0.0 for x, a in zip(sigma + [None, None], self.angle)])
        sig[names.index('stretch')] = s.stretch
        sig[names.index('offset')] = s.offset
        sig[names.index('log_scale')] = s.log_scale
        self.sigma = sig
        self.n_lat, self.n_lon = len(s.lat_mode_deg), len(s.lon_mode_deg)
        self.v_ref = v_ref
        self.min_speed = s.min_speed
        self._weight_cache = {}

    def _displacement(self, p, lat, lon):
        """North and east displacement (great-circle radians) before the taper."""
        lon = np.asarray(lon)
        dlat = p[1] + 0 * lon
        dlon = p[0] + 0 * lon
        j = 3
        for k in range(1, self.n_lat + 1):
            dlat = dlat + p[j] * np.cos(k * lon) + p[j + 1] * np.sin(k * lon)
            j += 2
        for k in range(1, self.n_lon + 1):
            dlon = dlon + p[j] * np.cos(k * lon) + p[j + 1] * np.sin(k * lon)
            j += 2
        return np.asarray(lat) * p[2] + dlat, dlon

    def set_taper(self, width_deg, tracks, taper_remap=True):
        """Hold the warp back away from the spacecraft paths [(longitudes, latitudes), ...]."""
        grid = np.linspace(0, 2 * np.pi, 721)[:-1]
        trees = []
        for lon_t, lat_t in tracks:
            order = np.argsort(lon_t)
            lat_g = np.interp(grid, np.asarray(lon_t)[order], np.asarray(lat_t)[order], period=2 * np.pi)
            trees.append(cKDTree(_unit(lat_g, grid)))
        self.taper = (np.deg2rad(width_deg), trees, taper_remap)
        self._weight_cache = {}

    def weight(self, lat, lon):
        """Taper: Gaussian in great-circle distance from the nearest spacecraft path (1 on the paths)."""
        if self.taper is None:
            return 1.0
        width, trees, _ = self.taper
        lat, lon = np.broadcast_arrays(np.asarray(lat, float), np.asarray(lon, float))
        key = (lat.shape, hash(lat.tobytes()), hash(lon.tobytes()))
        if key in self._weight_cache:
            return self._weight_cache[key]
        pts = _unit(lat, lon).reshape(-1, 3)
        w = np.zeros(lat.shape)
        for tree in trees:
            d = _angle(tree.query(pts)[0]).reshape(lat.shape)
            w = np.maximum(w, np.exp(-d**2 / (2 * width**2)))
        if len(self._weight_cache) < 64:
            self._weight_cache[key] = w
        return w

    def source(self, p, lat, lon):
        """Source point of each output point."""
        lat, lon = np.broadcast_arrays(np.asarray(lat, float), np.asarray(lon, float))
        dlat, dlon = self._displacement(p, lat, lon)
        w = self.weight(lat, lon)
        if self.taper is not None and self.fold_limit:
            dlat = self.fold_limit * np.tanh(dlat / self.fold_limit)
        return self._sphere_step(lat, lon, w * dlat, w * dlon, w * p[0])

    @staticmethod
    def _sphere_step(lat, lon, north, east, rotation):
        """Follow the great circle with initial direction (north, east) by |(north, east)| (the east
        component excluding the rotation), then rotate by `rotation` about the solar axis."""
        east = east - rotation
        size = np.hypot(north, east)
        safe = np.where(size > 0, size, 1.0)
        x = _unit(lat, lon)
        e_hat = np.stack([-np.sin(lon), np.cos(lon), np.zeros(np.shape(lon))], axis=-1)
        n_hat = np.stack([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)], axis=-1)
        direction = (north / safe)[..., None] * n_hat + (east / safe)[..., None] * e_hat
        y = np.cos(size)[..., None] * x + np.sin(size)[..., None] * direction
        lat_s = np.arcsin(np.clip(y[..., 2], -1, 1))
        lon_s = np.arctan2(y[..., 1], y[..., 0]) + rotation
        return lat_s, lon_s % (2 * np.pi)

    def remap(self, p, v, weight=1.0):
        w = weight if (self.taper is not None and self.taper[2]) else 1.0
        return np.maximum(self.v_ref + np.exp(w * p[-1]) * (v - self.v_ref) + w * p[-2], self.min_speed)

    def readable(self, p):
        return {n: (np.rad2deg(x) if a else x) for n, x, a in zip(self.names, p, self.angle)}


class TrackModel:
    """Observation operator for one spacecraft track (HUX speed, traced polarity, age-dependent errors)."""

    def __init__(self, track, forecast_time, inner_radius, settings):
        n = settings.n_longitude
        self.track = track
        self.settings = settings
        self.problem = problem = HUXWindow(forecast_time, inner_radius, n)
        series = track.speed
        lon = 0.0 if series.longitude is None else float(_values(series.longitude, u.rad))
        self.lon_bin = int(np.round(lon / (2 * np.pi / n)))
        mid = (problem.start_mjd + problem.end_mjd) / 2
        distance = (sun.earth_distance(Time(mid, format='mjd')).to_value(u.AU)
                    if series.radius is None else float(_values(series.radius, u.AU)))
        self.index = int(np.round((distance * u.AU.to(u.km) - problem.radius[0]) / problem.dr))
        if not 0 <= self.index < len(problem.radius):
            raise ValueError(f'{series.name}: observation radius is outside the model grid.')
        self.transit_km = problem.radius[self.index] - problem.radius[0]
        self.c = problem.dr * OMEGA / (2 * np.pi / n)
        times = problem.observation_times
        self.state_times = times[(np.arange(n) - self.lon_bin) % n]
        self.state_lon = problem.state_longitude
        self.lat_state = _latitude_function(track.latitude)(self.state_times)
        self.end = problem.end_mjd
        bins = problem.bin_speeds(series)
        selected = np.flatnonzero(np.isfinite(bins) & (bins > 0) & (bins < 5000))
        self.states, self.y = (selected + self.lon_bin) % n, bins[selected]
        self.speed_age = self._age(self.state_times[self.states], self.y)
        self.pol_states, self.pol_y = self._bin_polarity(track.polarity)
        observed = self._speed_lookup()
        self.pol_age = self._age(self.state_times[self.pol_states], observed[self.pol_states])

    def _speed_lookup(self):
        speeds = np.full(len(self.state_lon), np.nan)
        speeds[self.states] = self.y
        return np.where(np.isfinite(speeds), speeds, np.nanmean(self.y) if len(self.y) else 400.0)

    def _age(self, t_obs, speed):
        transit = self.transit_km / np.maximum(speed, 100.0) / 86400
        return np.maximum(self.end - (t_obs - transit), 0.0)

    def _bin_polarity(self, polarity):
        """Observed polarity averaged in each state bin, after an optional running mean."""
        if polarity is None:
            return np.zeros(0, int), np.zeros(0)
        t = np.atleast_1d(_time(polarity[0]).mjd)
        value = np.asarray(polarity[1], float)
        good = np.isfinite(t) & np.isfinite(value) & (np.abs(value) <= 1)
        t, value = t[good], value[good]
        hours = self.settings.polarity_smooth_hours
        if hours and len(t) > 1:
            o = np.argsort(t)
            t, value = t[o], value[o]
            lo = np.searchsorted(t, t - hours / 48, side='left')
            hi = np.searchsorted(t, t + hours / 48, side='right')
            c = np.r_[0.0, np.cumsum(value)]
            value = (c[hi] - c[lo]) / (hi - lo)
        centres = self.problem.observation_times[::-1]
        half = (centres[1] - centres[0]) / 2
        edges = np.r_[centres[0] - half, (centres[:-1] + centres[1:]) / 2, centres[-1] + half]
        edges = np.clip(edges, self.problem.start_mjd, self.problem.end_mjd)
        which = np.searchsorted(edges, t, side='right') - 1
        keep = (which >= 0) & (which < len(centres)) & (t < self.problem.end_mjd)
        total = np.bincount(which[keep], value[keep], len(centres))
        count = np.bincount(which[keep], minlength=len(centres))
        bins = np.full(len(centres), np.nan)
        bins[count > 0] = total[count > 0] / count[count > 0]
        bins = bins[::-1]
        k = np.flatnonzero(np.isfinite(bins))
        return (k + self.lon_bin) % len(centres), bins[k]

    def set_errors(self, prior_track):
        s = self.settings
        sigma0 = s.speed_sigma
        if sigma0 is None and self.track.speed.uncertainty is not None:
            sigma0 = float(_values(self.track.speed.uncertainty, u.km / u.s))
        if sigma0 is None:
            sigma0 = 0.1 * self.problem.forward(prior_track)[self.index].mean()
        growth = lambda age: 1 - np.exp(-age / s.age_tau_days)
        self.sigma_v = np.sqrt(sigma0**2 + s.age_sigma_inf**2 * growth(self.speed_age))
        self.sigma_p = np.sqrt(s.polarity_sigma**2 + s.polarity_sigma_inf**2 * growth(self.pol_age))

    def boundary(self, warp, p, v_sampler, pol_sampler, pol_width):
        """Speed and smooth polarity at 0.1 AU along the track for warp parameters p."""
        lat_s, lon_s = warp.source(p, self.lat_state, self.state_lon)
        v = warp.remap(p, v_sampler(lat_s, lon_s), warp.weight(self.lat_state, self.state_lon))
        return v, np.tanh(pol_sampler(lat_s, lon_s) / pol_width)

    def trace(self, field, values, states):
        """Carry 0.1 AU values out to the spacecraft along the HUX characteristics."""
        position = states.astype(float)
        for i in range(self.index - 1, -1, -1):
            position = position + self.c / _periodic_interp(field[i], position)
        return _periodic_interp(values, position)

    def predict(self, warp, p, v_sampler, pol_sampler, pol_width):
        x, pol = self.boundary(warp, p, v_sampler, pol_sampler, pol_width)
        field = self.problem.forward(x)
        speed = field[self.index][self.states]
        polarity = self.trace(field, pol, self.pol_states) if len(self.pol_states) else np.zeros(0)
        return x, field, speed, polarity

    def residuals(self, *args):
        _, _, speed, polarity = self.predict(*args)
        return np.r_[(self.y - speed) / self.sigma_v, (self.pol_y - polarity) / self.sigma_p]


@dataclass
class WarpResult:
    speed_map: u.Quantity
    polarity_map: np.ndarray       # Br' in the input units of br_map
    prior_speed_map: u.Quantity
    prior_polarity_map: np.ndarray
    spread_map: u.Quantity         # posterior standard deviation of V'
    longitude: u.Quantity
    latitude: u.Quantity
    parameters: dict               # degrees for angles, km/s for offset
    parameter_sd: dict
    z: np.ndarray                  # normalised parameters (prior N(0, I))
    covariance: np.ndarray         # posterior covariance of z
    tracks: list
    initial_cost: float
    final_cost: float
    optimizer: object
    warp: Warp
    adapted: object = None         # gradient, latitude prior scale and taper width

    def speed_at(self, latitude):
        """Posterior speed versus longitude at a latitude (rad or Quantity)."""
        lat = float(_values(latitude, u.rad))
        sampler = MapSampler(self.speed_map.value, self.longitude.value, self.latitude.value)
        return sampler(np.full(len(self.longitude), lat), self.longitude.value) * u.km / u.s


# Fitted to 1,321 pairs of WSA 5.x maps one rotation apart (2006-2022): binned by the first map's
# relative speed gradient within 10 deg of the equator (g, % of the band's median speed per degree),
# the median RMS latitude shift between the maps (deg, |lat| <= 35) and the Gaussian width (deg) of the
# correlation between fitted latitude shifts 18 deg apart.
ADAPT_GRADIENT = np.array([1.95, 2.44, 2.86, 3.42, 4.44, 5.47, 6.88])
ADAPT_LAT_RMS = np.array([16.5, 16.2, 13.8, 11.3, 7.8, 7.8, 7.9])
ADAPT_WIDTH = np.array([26.1, 23.4, 24.1, 21.4, 17.0, 15.9, 12.5])
FOURIER_LAT_RMS = 13.0   # RMS latitude shift implied by the default Fourier priors


def ecliptic_gradient(speed_map, latitude):
    """Mean |dV/dlat| within 10 deg of the equator, % of the band's median speed per degree."""
    v = np.asarray(speed_map, float)
    lat = np.rad2deg(np.asarray(latitude, float))
    mid = (lat[1:] + lat[:-1]) / 2
    grad = np.abs(np.diff(v, axis=0)) / np.abs(np.diff(lat))[:, None]
    return float(100 * grad[np.abs(mid) <= 10].mean() / np.median(v[np.abs(lat) <= 10]))


def adapt_settings(settings, speed_map, latitude):
    """Taper width and latitude prior widths from the prior map. Returns (settings, gradient, scale)."""
    g = ecliptic_gradient(speed_map, latitude)
    scale = float(np.interp(g, ADAPT_GRADIENT, ADAPT_LAT_RMS)) / FOURIER_LAT_RMS
    width = settings.adapt_width_scale * float(np.interp(g, ADAPT_GRADIENT, ADAPT_WIDTH))
    new = replace(settings, taper_deg=width, lat_shift_deg=settings.lat_shift_deg * scale,
                  stretch=settings.stretch * scale,
                  lat_mode_deg=tuple(w * scale for w in settings.lat_mode_deg), adapt_to_map=False)
    return new, g, scale


def warp_maps(warp, p, v_sampler, br_sampler, longitude, latitude):
    """Apply a deformation and remap to the whole map grid."""
    lon, lat = np.meshgrid(longitude, latitude)
    lat_s, lon_s = warp.source(p, lat, lon)
    return warp.remap(p, v_sampler(lat_s, lon_s), warp.weight(lat, lon)), br_sampler(lat_s, lon_s)


def warpDA(forecast_time, tracks, speed_map, br_map, longitude, latitude,
               inner_radius=0.1 * u.AU, *, settings=WarpSettings()):
    """Deform a WSA (V, Br) map to fit speed and polarity from one or more spacecraft.

    speed_map: (lat, lon) speeds at the inner boundary (deaccelerate 1-AU calibrated WSA speeds first).
    br_map: (lat, lon) radial field, any units (only its sign and shape matter).
    """
    lon, lat = _values(longitude, u.rad), _values(latitude, u.rad)
    v = _values(speed_map, u.km / u.s)
    br = np.asarray(getattr(br_map, 'value', br_map), float)
    if v.shape != (len(lat), len(lon)) or br.shape != v.shape:
        raise ValueError('speed_map and br_map must both have shape (n_latitude, n_longitude).')
    if not (np.all(np.isfinite(v) & (v > 0)) and np.all(np.isfinite(br))):
        raise ValueError('Maps must be finite, with positive speeds.')
    for axis in (lon, lat):
        if np.any(np.abs(np.diff(axis) - (axis[1] - axis[0])) > 1e-6):
            raise ValueError('Map grids must be uniform.')
    tracks = [tracks] if isinstance(tracks, Track) else list(tracks)
    adapted = None
    if settings.adapt_to_map:
        settings, gradient, scale = adapt_settings(settings, v, lat)
        adapted = dict(gradient=gradient, lat_scale=scale, taper_deg=settings.taper_deg)
    warp = Warp(settings, float(np.median(v[np.abs(lat) < np.deg2rad(30)])))
    pol_width = settings.polarity_width_deg
    v_sampler, br_sampler = MapSampler(v, lon, lat), MapSampler(br, lon, lat)
    pol_sampler = MapSampler(signed_distance(br, lon, lat), lon, lat)
    models = [TrackModel(t, forecast_time, inner_radius, settings) for t in tracks]
    if settings.taper_deg is not None:
        warp.set_taper(settings.taper_deg, [(m.state_lon, m.lat_state) for m in models], settings.taper_remap)
        if settings.fold_limit:
            warp.fold_limit = settings.fold_limit * np.deg2rad(settings.taper_deg)
    p0 = np.zeros(len(warp.sigma))
    for m in models:
        m.set_errors(m.boundary(warp, p0, v_sampler, pol_sampler, pol_width)[0])
    if not any(len(m.y) + len(m.pol_y) for m in models):
        raise ValueError('No observations in the assimilation window.')

    def residual(z):
        p = z * warp.sigma
        return np.concatenate([z] + [m.residuals(warp, p, v_sampler, pol_sampler, pol_width) for m in models])

    rng = np.random.default_rng(settings.seed)
    starts = [np.zeros(len(p0))] + [rng.standard_normal(len(p0)) for _ in range(settings.n_starts - 1)]
    best = None
    for z0 in starts:
        fit = least_squares(residual, z0, method='trf', diff_step=settings.diff_step,
                            x_scale=1.0, max_nfev=settings.max_nfev)
        if best is None or fit.cost < best.cost:
            best = fit
    if not best.success:
        warnings.warn(f'warpDA: solver did not converge ({best.message}).', RuntimeWarning, stacklevel=2)
    z = best.x
    covariance = np.linalg.inv(best.jac.T @ best.jac)
    p = z * warp.sigma
    v_post, br_post = warp_maps(warp, p, v_sampler, br_sampler, lon, lat)
    draws = rng.multivariate_normal(z, covariance, settings.n_spread_samples)
    sample_maps = np.array([warp_maps(warp, d * warp.sigma, v_sampler, br_sampler, lon, lat)[0] for d in draws])
    sd = np.sqrt(np.diag(covariance)) * warp.sigma

    track_out = []
    for m in models:
        x_b, _, speed_b, pol_b = m.predict(warp, p0, v_sampler, pol_sampler, pol_width)
        x_a, _, speed_a, pol_a = m.predict(warp, p, v_sampler, pol_sampler, pol_width)
        track_out.append(dict(
            name=m.track.name, state_longitude=m.state_lon * u.rad, latitude=m.lat_state * u.rad,
            prior_boundary=x_b * u.km / u.s, posterior_boundary=x_a * u.km / u.s,
            times=m.state_times[m.states], observed=m.y, prior=speed_b, posterior=speed_a,
            sigma=m.sigma_v, age=m.speed_age,
            polarity_times=m.state_times[m.pol_states], polarity_observed=m.pol_y,
            polarity_prior=pol_b, polarity_posterior=pol_a, polarity_sigma=m.sigma_p))

    return WarpResult(
        speed_map=v_post * u.km / u.s, polarity_map=br_post,
        prior_speed_map=v * u.km / u.s, prior_polarity_map=br,
        spread_map=sample_maps.std(axis=0) * u.km / u.s,
        longitude=lon * u.rad, latitude=lat * u.rad,
        parameters=warp.readable(p), parameter_sd=warp.readable(sd),
        z=z, covariance=covariance, tracks=track_out,
        initial_cost=float(0.5 * np.sum(residual(np.zeros(len(p0)))**2)),
        final_cost=float(best.cost), optimizer=best, warp=warp, adapted=adapted)


def read_wsa_maps(path):
    """Read V (km/s) and Br from a WSA FITS file, rotated to Carrington longitude.

    Plane 0 is Br, plane 1 is V, as in WSA 5.x/6.x products; returns (v_map, br_map, longitude,
    latitude, map_time) with shapes (lat, lon). The longitude rotation is nearest-neighbour, as in BRaVDA.
    """
    from astropy.io import fits
    from astropy.time import Time
    from scipy.interpolate import interp1d
    with fits.open(path) as hdul:
        header, data = hdul[0].header, np.asarray(hdul[0].data, float)
    step = np.deg2rad(header['GRID'] if 'GRID' in header else header['LONSTEP'])
    edge = np.deg2rad(header['CARRLONG']) % (2 * np.pi)
    lon = np.arange(0, 2 * np.pi - 1e-9, step) + step / 2
    lat = np.arange(-np.pi / 2, np.pi / 2 - 1e-9, step) + step / 2
    source = (lon + edge) % (2 * np.pi)
    rotate = lambda plane: np.array([interp1d(source, row, kind='nearest', fill_value='extrapolate')(lon)
                                     for row in plane])
    br, v = rotate(data[0]), rotate(data[1])
    return v * u.km / u.s, br, lon * u.rad, lat * u.rad, Time(header['OBSJUL'], format='jd')
