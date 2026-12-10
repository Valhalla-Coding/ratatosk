"""Downloads the newest llama.cpp build that fits this machine into DEST/backend (see ratatosk/enginestore.py).
Used by install.sh and install.ps1 after Ratatosk is installed. Usage: python scripts/get_engine.py DEST

RATATOSK_CUDA=12 (or 13) caps the CUDA major version; normally it follows the card and the driver."""
import sys
from pathlib import Path

from ratatosk.enginestore import install_cli

if __name__ == "__main__":
    install_cli(Path(sys.argv[1]).expanduser())
