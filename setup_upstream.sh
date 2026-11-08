#!/usr/bin/env bash
# Fetch the upstream TCM code (MIT licence) at the commit this project was developed against.
set -euo pipefail
mkdir -p third_party
[ -d third_party/LIC_TCM ] || git clone https://github.com/jmliu206/LIC_TCM.git third_party/LIC_TCM
git -C third_party/LIC_TCM checkout -q 6c6d7a364817a4c372bd210dbbcb175f9172caa0
echo "upstream ready: third_party/LIC_TCM"
