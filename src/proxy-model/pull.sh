#!/usr/bin/env bash
# Pull the phase-0 ScanNet++ subset from S3: only the files episode building needs.
# DL3DV is not pulled: it is read from the copies already on the cluster (dl3dv_local.py).
#
#   bash src/proxy-model/pull.sh meta    # metadata and splits (< 1 MB)
#   bash src/proxy-model/pull.sh pilot   # 3 scenes, 2.8 GB
#   bash src/proxy-model/pull.sh full    # the 124 scenes in selection/scannetpp_reference.txt, 58.6 GB (pilot included)
#
# Without --run it only prints the commands. Add --run to execute them, e.g.
#   bash src/proxy-model/pull.sh pilot --run
# DRYRUN=1 passes --dryrun to aws: it lists what would be copied and copies nothing.
# Destination: $PROXY_DATA/scannetpp, with PROXY_DATA defaulting to /mnt/data/nathan.reilly/datasets.
#
# Per scene (median 405 MB of the scene's 11-38 GB):
#   dslr/resized_images, resized_anon_masks   fisheye DSLR photos (1752x1168) and anonymisation masks
#   dslr/nerfstudio/transforms.json            poses and fisheye intrinsics
#   dslr/train_test_lists.json                 which photos are off-trajectory test views
#   scans/mesh_aligned_0.05.ply                laser-scan mesh: depth for visibility masks
#   scans/scanner_poses.json                   scanner (panorama) positions
#   panocam/resized_*                          360-degree panoramas with depth and ray maps
set -euo pipefail

MODE=${1:?usage: pull.sh meta|pilot|full [--run]}
RUN=${2:-}
HERE=$(cd "$(dirname "$0")" && pwd)
DATA=${PROXY_DATA:-/mnt/data/nathan.reilly/datasets}
export SPP=$DATA/scannetpp
export DRYFLAG=${DRYRUN:+--dryrun}
JOBS=${JOBS:-8}

# The filters, as an array so no shell or xargs ever sees an unquoted '*'.
FILTERS=(--exclude '*'
         --include '_INGEST_COMPLETE.json'
         --include 'dslr/resized_images/*' --include 'dslr/resized_anon_masks/*'
         --include 'dslr/nerfstudio/transforms.json' --include 'dslr/train_test_lists.json'
         --include 'scans/mesh_aligned_0.05.ply' --include 'scans/scanner_poses.json'
         --include 'panocam/resized_*')

pull_scene() {
  local s=$1
  # shellcheck disable=SC2086
  aws s3 sync "s3://data-public/scannet-pp/data/$s" "$SPP/data/$s" --only-show-errors $DRYFLAG "${FILTERS[@]}" \
    && echo "done $s" || echo "FAILED $s" >&2
}

print_scene() {
  printf 'aws s3 sync s3://data-public/scannet-pp/data/%s %s/data/%s --only-show-errors' "$1" "$SPP" "$1"
  printf " %q" "${FILTERS[@]}"
  echo
}

case $MODE in
  meta)
    if [[ $RUN == --run ]]; then
      mkdir -p "$SPP"
      aws s3 sync s3://data-public/scannet-pp/metadata "$SPP/metadata" --only-show-errors $DRYFLAG
      aws s3 sync s3://data-public/scannet-pp/splits "$SPP/splits" --only-show-errors $DRYFLAG
    else
      echo "aws s3 sync s3://data-public/scannet-pp/metadata $SPP/metadata --only-show-errors"
      echo "aws s3 sync s3://data-public/scannet-pp/splits $SPP/splits --only-show-errors"
    fi
    ;;
  pilot|full)
    LIST=$HERE/selection/scannetpp_${MODE/full/reference}.txt
    if [[ $RUN == --run ]]; then
      mkdir -p "$SPP/data"
      # each worker gets the scene id as $1 and calls the exported function: no quote mangling
      export -f pull_scene
      export FILTERS_STR
      FILTERS_STR=$(printf '%q ' "${FILTERS[@]}")
      xargs -P "$JOBS" -I{} bash -c 'eval "FILTERS=($FILTERS_STR)"; pull_scene "$1"' _ {} < "$LIST"
      echo "ScanNet++ scenes: $(ls "$SPP/data" | wc -l)"; du -sh "$SPP/data"
    else
      while read -r s; do print_scene "$s"; done < "$LIST"
    fi
    ;;
  *) echo "unknown mode $MODE" >&2; exit 2 ;;
esac
