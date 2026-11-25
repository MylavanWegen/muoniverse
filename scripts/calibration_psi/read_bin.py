# read in timestamp binary
import sys
from pathlib import Path
from datetime import datetime

# default file, used when you press Run in VS Code
DEFAULT_FILE = 'timestamps_27_05_2024.bin.bak2'

if len(sys.argv) > 1:
    name = Path(sys.argv[1])                      # name given in the terminal
else:
    name = Path(__file__).parent / DEFAULT_FILE   # file next to this script

with open(name, 'rb') as binary_file:
    while True:
        time_bytes = binary_file.read(8)
        if len(time_bytes) < 8:
            break  # end of file
        time_int = int.from_bytes(time_bytes, byteorder='little')
        print(datetime.fromtimestamp(time_int / 1000))