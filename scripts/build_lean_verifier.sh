#!/usr/bin/env bash
# Build the interactive verifier. The independent grader uses its existing image.
set -euo pipefail
repo_root=$(cd "$(dirname "$0")/.." && pwd)
build_dir=$(mktemp -d)
trap 'rm -rf "$build_dir"' EXIT
git clone --quiet https://github.com/project-numina/kimina-lean-server.git "$build_dir"
git -C "$build_dir" checkout --quiet fb2393de3461db35eda4c714e3fd21187e92ec90
git -C "$build_dir" apply "$repo_root/deploy/eidf/kimina-verifier.patch"
docker build --build-arg LEAN_SERVER_LEAN_VERSION=v4.33.1 \
    --build-arg REPL_REPO_URL=https://github.com/augustepoiroux/repl.git \
    --build-arg REPL_BRANCH=v1.4.0_lean-toolchain-v4.33.1 \
    --build-arg MATHLIB_BRANCH=v4.33.1 \
    -t "${1:-aria-kimina-lean:4.33.1-verifier-v1}" "$build_dir"
