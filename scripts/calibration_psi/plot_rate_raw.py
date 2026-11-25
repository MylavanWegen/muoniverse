# Plot the raw muon count rate in 30-minute bins (no filtering, no noise removal)
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from config import load_config

cfg = load_config()
raw_dir = cfg["paths"]["raw_data"]        # already a Path
for f in raw_dir.glob("*.dat"):
    ...
    
# default file, used when you press Run in VS Code
DEFAULT_FILE = 'timestamps_27_05_2024.bin.bak2'
BIN_MINUTES = 30

if len(sys.argv) > 1:
    name = Path(sys.argv[1])
else:
    name = Path(__file__).parent / DEFAULT_FILE

# read: 8-byte little-endian unsigned integers = Unix time in milliseconds
t_ms = np.fromfile(name, dtype='<u8').astype(np.int64)
t_ms.sort()

# make 30-minute bins starting at the first event
bin_ms = BIN_MINUTES * 60 * 1000
edges = np.arange(t_ms[0], t_ms[-1] + bin_ms, bin_ms)
counts, _ = np.histogram(t_ms, bins=edges)
errors = np.sqrt(counts)  # Poisson uncertainty

# bin centres as dates (local time of this computer)
centres = [datetime.fromtimestamp((e + bin_ms / 2) / 1000) for e in edges[:-1]]

print(f'File: {name.name}')
print(f'Events: {len(t_ms)}')
print(f'Mean per {BIN_MINUTES} min: {counts.mean():.1f}')

fig, ax = plt.subplots(figsize=(10, 4))
ax.errorbar(centres, counts, yerr=errors, fmt='o', ms=3, capsize=2)
ax.set_ylabel(f'Counts per {BIN_MINUTES} min')
ax.set_xlabel('Time')
ax.set_title(f'Raw counts per {BIN_MINUTES} min (no filtering) – {name.name}')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%d.%m %H:%M'))
ax.grid(alpha=0.3)
fig.autofmt_xdate()
fig.tight_layout()

out = name.parent / (name.name + f'_raw_{BIN_MINUTES}min.png')
fig.savefig(out, dpi=130)
print(f'Plot saved: {out}')
plt.show()
