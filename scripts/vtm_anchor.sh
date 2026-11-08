#!/usr/bin/env bash
# Build VTM-12.1 (the VVC reference encoder TCM reports against) and run intra coding on Kodak
# through CompressAI's benchmark tool. Result: results/vtm_results.json
# Usage: bash scripts/vtm_anchor.sh kodak
set -euo pipefail
DATA="${1:?usage: vtm_anchor.sh <image-folder>}"
QPS="${QPS:-22,27,32,37,42,47}"
VTM_DIR="${VTM_DIR:-third_party/VVCSoftware_VTM}"

if [ ! -d "$VTM_DIR" ]; then
  git clone --branch VTM-12.1 --depth 1 https://vcgit.hhi.fraunhofer.de/jvet/VVCSoftware_VTM.git "$VTM_DIR"
fi
if [ ! -f "$VTM_DIR/bin/EncoderAppStatic" ]; then
  # Modern compilers need: C++17, <cstdint>, and warnings must not be errors.
  sed -i 's/-Werror//; s/warnings-as-errors//' "$VTM_DIR/CMakeLists.txt" || true
  cmake -S "$VTM_DIR" -B "$VTM_DIR/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=17 \
        -DCMAKE_CXX_FLAGS="-include cstdint -Wno-deprecated-declarations"
  cmake --build "$VTM_DIR/build" -j"$(nproc)"
  # CompressAI's bench expects these names.
  ln -sf "$(find "$VTM_DIR/bin" -name EncoderApp -type f | head -1)" "$VTM_DIR/bin/EncoderAppStatic"
  ln -sf "$(find "$VTM_DIR/bin" -name DecoderApp -type f | head -1)" "$VTM_DIR/bin/DecoderAppStatic"
fi
mkdir -p results
python -m compressai.utils.bench vtm "$DATA" -q "$QPS" \
  -b "$(dirname "$(readlink -f "$VTM_DIR/bin/EncoderAppStatic")")" \
  -c "$VTM_DIR/cfg/encoder_intra_vtm.cfg" > results/vtm_results.json
echo "wrote results/vtm_results.json"
