"""warpDA demo: revise the WSA map for one date with the previous 27 days of OMNI.

    python demo.py 2024-05-01
"""
from pathlib import Path
import sys

import matplotlib.image as mpimg
import matplotlib.pyplot as plt

import warp_forecast as wf

date = sys.argv[1] if len(sys.argv) > 1 else '2024-05-01'
out_dir = Path('results')

# Find the prior WSA map and OMNI data (CCMC/SPDF, else the local data folder), run warpDA, and write
# warp_<time>.fits (revised map), .png (maps + speed and polarity at OMNI) and .csv (OMNI series).
result = wf.run(date, out_dir=out_dir)

# The revised map, as arrays
v_revised = result.speed_map          # km/s at 0.1 AU, shape (latitude, longitude)
br_revised = result.polarity_map      # warped Br (sign gives the polarity)
spread = result.spread_map            # km/s, uncertainty from the fit

# Show the figure written by run()
png = sorted(out_dir.glob('warp_*.png'))[-1]
plt.figure(figsize=(14, 11))
plt.imshow(mpimg.imread(png))
plt.axis('off')
plt.show()
