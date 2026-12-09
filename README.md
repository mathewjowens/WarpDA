# warpDA

Revise a WSA solar wind map with in situ observations by **deforming the map on the sphere**.

warpDA takes the latest GONG-z WSA map and the previous 27 days of OMNI data, and finds a smooth deformation of the map (plus a gentle speed remap) that best fits the observed solar wind speed and magnetic polarity at Earth. Speed and Br move together, so the revised map keeps WSA's structure: streams stay sharp, and slow wind stays wrapped around the heliospheric current sheet (HCS).

![Example: prior and revised maps, and speed and polarity at OMNI, for 2024-05-01](example.png)

## Quick start

```bash
pip install -r requirements.txt
python demo.py 2024-05-01
```

or from Python:

```python
import warp_forecast as wf

result = wf.run('2024-05-01', out_dir='results')
result.speed_map, result.polarity_map, result.spread_map   # revised V (0.1 AU), Br, uncertainty
```

This downloads the WSA map from [CCMC](https://iswa.gsfc.nasa.gov/iswa_data_tree/model/solar/) and hourly OMNI from [SPDF](https://spdf.gsfc.nasa.gov/pub/data/omni/omni_cdaweb/hourly/), caches them in a local data folder (`$WARPDA_DATA`, else `./data`), and writes to `results/`:

| File | Contents |
|---|---|
| `warp_<time>.fits` | Revised map in Carrington longitude. Planes: 0 warped Br, 1 speed (WSA 1-AU calibration), 2 speed at 21.5 Rs, 3 speed spread, 4 prior speed. Planes 0 and 1 follow the WSA layout. |
| `warp_<time>.png` | Prior and revised maps with the OMNI track; speed and polarity at OMNI. |
| `warp_<time>.csv` | OMNI series: observed, prior and revised speed and polarity. |

Use `--icme-list` (Richardson & Cane CSV) to blank ICMEs from the OMNI data.

## Files

- `warpDA.py`: the method. Needs only numpy, scipy, astropy and sunpy.
- `warp_forecast.py`: data download and reading, running warpDA, writing outputs (also a command-line script: `python warp_forecast.py 2024-05-01 --out results`).
- `demo.py`: the example above.

## Method

- **Deformation**: a rotation about the solar axis plus smooth north/east displacements (latitude shift and stretch, Fourier orders 1–4 in longitude), followed along great circles, so it is consistent over the whole sphere. 21 parameters with Gaussian priors.
- **Taper**: corrections fade with great-circle distance from the spacecraft path, so far from the observations the map returns to WSA. The width (about 8° at solar minimum, 16° at maximum) and the latitude priors are set from the prior map's speed gradient near the ecliptic.
- **Observations**: boundary speeds at 0.1 AU are propagated with a HUX (upwind) model with residual acceleration. Polarity is the sign of B on the Parker spiral (24-h running mean), compared with the map's smoothed polarity carried along the same flow characteristics. Errors grow with the age of the data.
- **Fit**: Gauss–Newton from several starts; the spread map comes from sampling the posterior parameter covariance.

## Performance

On 2008–2021 data (27-day windows, OMNI assimilated, STEREO-A withheld), the STEREO-A speed RMSE is 87 km/s, against 112 km/s for the WSA prior. Adding STEREO-B as a second assimilated spacecraft (2008–2014) brings it to 78 km/s.

## Limitations

- A deformation only rearranges what is already in the WSA map: it cannot create a missing stream or remove a sector.
- The map is assumed steady over the 27-day window; transients (ICMEs) are not modelled.
- OMNI2 hourly data lag real time by weeks to months, so the most recent dates will not run.

## Licence

MIT (see `LICENSE`).
