# read in timestamp binary
import sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so scripts/config.py is found
from config import data_file

# ── change this to read a different test file (VS Code Run button) ──
# A plain name is looked up in the raw_data folder from config/local.yaml.
DEFAULT_FILE = 'timestamps_empty.bin'

name = data_file(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_FILE)
print(f"Reading {name}")

with open(name, 'rb') as binary_file:
    while True:
        time_bytes = binary_file.read(8)
        if len(time_bytes) < 8:
            break  # end of file
        time_int = int.from_bytes(time_bytes, byteorder='little')
        print(datetime.fromtimestamp(time_int / 1000))