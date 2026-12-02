#!/usr/bin/env bash
# Installs Ratatosk on Ubuntu from this folder: a virtualenv, the llama.cpp engine, and (if you want) a background service.
# Usage: ./install.sh        Engine goes to ~/ratatosk/engine (what Ratatosk looks for), set RATATOSK_ENGINE to move it.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
engine="${RATATOSK_ENGINE:-$HOME/ratatosk/engine}"
ask() { read -r -p "$1 [y/N] " a; [[ "$a" =~ ^[Yy] ]]; }

python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null || { echo "Python 3.11 or newer is needed: sudo apt install python3 python3-venv" >&2; exit 1; }
[ -x "$here/venv/bin/python" ] || python3 -m venv "$here/venv" || { echo "sudo apt install python3-venv, then run this again" >&2; exit 1; }
"$here/venv/bin/pip" install -q "$here[tray]"
[ -x "$engine/backend/llama-server" ] && echo "engine already in $engine/backend (delete that folder to fetch a newer one)" \
  || "$here/venv/bin/python" "$here/scripts/get_engine.py" "$engine"

run=("$here/venv/bin/python" -m ratatosk --config "$here/data/settings.json")
if ask "Run Ratatosk in the background, as a service?"; then
  unit="$HOME/.config/systemd/user/ratatosk.service"
  mkdir -p "$(dirname "$unit")"
  sed -e "s|^WorkingDirectory=.*|WorkingDirectory=$here|" -e "s|^ExecStart=.*|ExecStart=${run[*]}|" "$here/deploy/ratatosk.service" > "$unit"
  systemctl --user daemon-reload
  if ask "Start it when the computer boots (even before you log in)?"; then
    systemctl --user enable ratatosk
    loginctl enable-linger "$USER"
  else
    systemctl --user disable ratatosk 2>/dev/null || true
  fi
  systemctl --user restart ratatosk
  echo "Running. Open http://$(hostname -I | cut -d' ' -f1):5960   (logs: journalctl --user -u ratatosk)"
else
  echo "Starting in this terminal; Ctrl+C stops it. Open http://localhost:5960"
  cd "$here" && exec "${run[@]}"
fi
