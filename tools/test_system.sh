#!/bin/sh
# What CI runs on a system it boots in a virtual machine, from a checkout:
#
#   sh tools/test_system.sh
#
# The installer goes first, on the system as it comes: it has to find Rust,
# and whatever else is missing, in the system's own packages. Then the
# program it built runs a model and takes itself away again, and then come the
# same tests as everywhere, built by that Rust. It installs packages, so run
# it on a machine that is made for that. `models/stories260K.gguf` has to be
# there (ggml-org/models on Hugging Face, in tinyllamas).
set -eu

uname -a
here=$PWD
model=$here/models/stories260K.gguf
[ -f "$model" ] || { echo "no $model" >&2; exit 1; }
sh -n install.sh

# From outside the checkout, as everyone runs it, and from source, which shows
# whether it can get itself a compiler there.
export SMALLM_PREFIX="$HOME/smallm-test/bin"
(cd "$HOME" && SMALLM_YES=1 SMALLM_FROM_SOURCE=1 sh "$here/install.sh" < /dev/null)
"$SMALLM_PREFIX/smallm" version
"$SMALLM_PREFIX/smallm" run "$model" "Once upon a time" -n 24 --temp 0
"$SMALLM_PREFIX/smallm" bench "$model" -p 64 -n 32 -r 1
"$SMALLM_PREFIX/smallm" uninstall --yes
test ! -e "$SMALLM_PREFIX/smallm"

# Packages go to places that are not always on the path.
export PATH="$PATH:/opt/ooce/bin:/opt/local/bin:/usr/pkg/bin:/usr/local/bin"
cargo --version
# A BSD gives a program less memory than it may ask for, and NetBSD's quarter
# of a gigabyte is not enough to compile in.
ulimit -d "$(ulimit -H -d)" 2>/dev/null || true
# Without debug info and the files of incremental builds the tests are 0.1 GB
# to write and link rather than 2.6 GB. Haiku spent an hour on those.
export CARGO_INCREMENTAL=0 CARGO_PROFILE_TEST_DEBUG=0 CARGO_PROFILE_DEV_DEBUG=0
SMALLM_TEST_MODELS="$here/models" SMALLM_TEST_REQUIRE=stories260K cargo test --locked --workspace --no-fail-fast
