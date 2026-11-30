#!/bin/bash
# copy_runs.sh -- copy the runs from Discovery's scratch1 to the external drive (run on the Mac).
#
# * shows the name of each file as it is copied, plus one overall progress line
# * hides the "skipping non-regular file" messages (the checkpoints/latest links are not needed
#   on the drive)
# * if no data arrives for STALL seconds, rsync gives up by itself and this script starts it
#   again; every restart continues where the last one stopped (only new or changed files are
#   copied, and --partial keeps half-copied files)
# * stops when a pass finishes without errors, or when you press Ctrl-C
#
# Usage:  bash scripts/copy_runs.sh            (from /Volumes/Haeil_SSD/simulations/rbc3d)
# Needs Homebrew rsync 3.x (brew install rsync) and the "discovery" entry in ~/.ssh/config.
# If the shared ssh login has expired, ssh asks for your password and Duo again.

SRC="discovery:/scratch1/jmhuh/rbc3d/runs/"
DST="/Volumes/Haeil_SSD/simulations/rbc3d/runs/"
STALL=120        # seconds without any data before rsync is restarted
MAX_TRIES=50     # give up after this many attempts
PAUSE=15         # seconds to wait before a restart

RSYNC="$(command -v rsync)"
if ! "$RSYNC" --version 2>/dev/null | head -1 | grep -q "version 3"; then
    for r in /opt/homebrew/bin/rsync /usr/local/bin/rsync; do
        [ -x "$r" ] && RSYNC="$r" && break
    done
fi
"$RSYNC" --version 2>/dev/null | head -1 | grep -q "version 3" ||
    { echo "This needs rsync 3.x: run  brew install rsync"; exit 1; }
[ -d "$DST" ] || { echo "No folder $DST: is the external drive plugged in?"; exit 1; }

trap 'echo; echo "=== stopped by you (Ctrl-C)"; exit 130' INT

try=1
while :; do
    echo "=== rsync pass $try started $(date '+%H:%M:%S')"
    "$RSYNC" -a --no-links --partial --timeout="$STALL" \
        --info=progress2,name1,nonreg0 "$SRC" "$DST"
    code=$?
    case $code in
        0)  echo "=== copy complete $(date '+%H:%M:%S')"; exit 0 ;;
        24) echo "=== copy complete $(date '+%H:%M:%S') (some files disappeared on Discovery while"
            echo "    copying: running jobs replace their checkpoints, so this is normal)"; exit 0 ;;
        20) echo "=== stopped"; exit 20 ;;
    esac
    if [ "$try" -ge "$MAX_TRIES" ]; then
        echo "=== giving up after $try passes (last rsync exit code $code)"; exit "$code"
    fi
    case $code in
        30)     why="no data for $STALL s (stalled)" ;;
        12|255) why="connection lost" ;;
        23)     why="some files could not be copied" ;;
        *)      why="rsync exit code $code" ;;
    esac
    echo "=== rsync stopped: $why; restarting in $PAUSE s (pass $((try + 1)) of at most $MAX_TRIES)"
    sleep "$PAUSE"
    try=$((try + 1))
done
