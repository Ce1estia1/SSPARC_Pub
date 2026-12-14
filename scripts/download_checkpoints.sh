#!/bin/bash
# Download the controller checkpoint into ./checkpoints/controller/policy.pt (71 MB), from the repository root:
#   bash scripts/download_checkpoints.sh
# The checkpoint is an asset of the GitHub release v1.0 (a tar file, same file in both repositories below). The
# unpacked file is checked against scripts/checkpoints.sha256. Needs curl or wget, tar and sha256sum (or shasum).
# SSPARC_CKPT_URL=<folder URL> downloads from somewhere else.
set -euo pipefail
TAG=v1.0
MIRRORS=(
  "https://github.com/Ce1estia1/SSPARC_Pub/releases/download/$TAG"
  "https://github.com/RCL-Robotics/SSPARC_Pub/releases/download/$TAG"
)
if [ -n "${SSPARC_CKPT_URL:-}" ]; then MIRRORS=("$SSPARC_CKPT_URL"); fi
cd "$(dirname "$0")/.."
fetch() {  # fetch <url> <file>
  if command -v curl > /dev/null; then curl -fL --retry 3 -o "$2" "$1"; else wget --tries=3 -O "$2" "$1"; fi
}
if command -v sha256sum > /dev/null; then SHA=(sha256sum); else SHA=(shasum -a 256); fi
mkdir -p checkpoints
tarball="ssparc-controller-$TAG.tar"
ok=0
for url in "${MIRRORS[@]}"; do
  echo "downloading $url/$tarball"
  if fetch "$url/$tarball" "checkpoints/$tarball.part"; then ok=1; break; fi
done
if [ "$ok" != 1 ]; then echo "could not download $tarball" >&2; rm -f "checkpoints/$tarball.part"; exit 1; fi
tar -xf "checkpoints/$tarball.part" -C checkpoints
rm "checkpoints/$tarball.part"
if ! (cd checkpoints && "${SHA[@]}" -c --quiet ../scripts/checkpoints.sha256); then
  echo "checkpoints/controller/: sha256 mismatch, see above" >&2; exit 1
fi
echo "checkpoints/controller/policy.pt: sha256 OK"
