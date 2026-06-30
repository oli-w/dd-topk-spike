#!/usr/bin/env bash
set -euo pipefail

# Clones differential-dataflow (master-next) and applies the visibility patch
# so that ReduceTactic and reduce_with_tactic are pub instead of pub(crate).
#
# Also rewrites Cargo.toml to remove workspace references, since we use it
# as a standalone [patch] override.

REPO="https://github.com/TimelyDataflow/differential-dataflow"
BRANCH="master-next"
DIR="dd-patched"

if [ -d "$DIR" ]; then
    echo "dd-patched/ already exists — skipping clone."
    echo "Delete it and re-run to refresh."
    exit 0
fi

echo "Cloning $REPO ($BRANCH)..."
git clone --depth 1 --branch "$BRANCH" "$REPO" "$DIR"

echo "Applying visibility patch..."
cd "$DIR"
git apply ../patches/pub-tactics.patch

echo "Removing workspace references from Cargo.toml..."
CARGO="differential-dataflow/Cargo.toml"

# Replace workspace-inherited fields with concrete values
sed -i '' 's/^edition\.workspace = true$/edition = "2021"/' "$CARGO"
sed -i '' 's/^rust-version\.workspace = true$/rust-version = "1.86"/' "$CARGO"

# Remove [lints] workspace reference
sed -i '' '/^\[lints\]$/,/^workspace = true$/d' "$CARGO"

# Replace workspace dep references with explicit versions
sed -i '' 's/timely\.workspace = true/timely = "0.30"/' "$CARGO"
sed -i '' 's/timely_container\.workspace = true/timely_container = "0.30"/' "$CARGO"
sed -i '' 's/columnar\.workspace = true/columnar = "0.13"/' "$CARGO"
sed -i '' 's/columnation\.workspace = true/columnation = "0.1"/' "$CARGO"

echo "Done. dd-patched/ is ready."
