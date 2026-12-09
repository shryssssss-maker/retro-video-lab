#!/usr/bin/env bash
# Copy each finished clip from a Colab run to this laptop, so that a lost
# session keeps what it did. Run inside WSL:
#   bash scripts/colab_collect.sh SESSION ARM MINUTES
set -u
colab=$HOME/.colab-cli-venv/bin/colab
session=$1
arm=$2
end=$(($(date +%s) + $3 * 60))
here=$(cd "$(dirname "$0")/.." && pwd)
dest=$here/artifacts/pedestrian/preds/$arm
remote=content/retro-video-lab/artifacts/pedestrian/preds/$arm
mkdir -p "$dest"
while [ "$(date +%s)" -lt "$end" ]; do
    for name in $("$colab" ls -s "$session" "$remote" 2>/dev/null | grep -o '[0-9A-Za-z_]*\.zip'); do
        if [ ! -f "$dest/$name" ]; then
            "$colab" download -s "$session" "$remote/$name" "$dest/$name.part" >/dev/null 2>&1 &&
                mv "$dest/$name.part" "$dest/$name" && echo "$(date +%H:%M) saved $name"
        fi
    done
    [ "$(find "$dest" -name '*.zip' | wc -l)" -ge 12 ] && break
    sleep 240
done
echo "collected $(find "$dest" -name '*.zip' | wc -l) of 12 clips"
