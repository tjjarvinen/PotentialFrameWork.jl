#!/usr/bin/env bash
# Package a validated model with its upstream MIT license from the checkpoint tag.
set -euo pipefail

if [[ $# != 4 ]]; then
    echo "Usage: $0 MODEL_ID MODEL.h5 UPSTREAM_LICENSE OUTPUT_DIRECTORY" >&2
    exit 2
fi
model_id=$1
case "$model_id" in
    mace-mp-0-small|mace-mp-0-medium|mace-mp-0b3-medium) ;;
    *) echo "Unknown foundation model ID $model_id" >&2; exit 2 ;;
esac
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
install -m 0644 "$2" "$stage/model.h5"
install -m 0644 "$3" "$stage/LICENSE"
mkdir -p "$4"
archive="$4/$model_id.tar.gz"
LC_ALL=C tar --format=ustar --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner \
    -C "$stage" -cf - LICENSE model.h5 | gzip -n > "$archive"
sha256sum "$archive"
gzip -dc "$archive" | julia --startup-file=no -e 'using Tar; println("git-tree-sha1 ", Tar.tree_hash(stdin))'
