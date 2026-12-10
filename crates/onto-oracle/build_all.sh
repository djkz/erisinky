#!/usr/bin/env bash
# One-command build, test, install (~/.local/bin/onto-oracle), and offline static Linux cross-build.
set -euo pipefail

CRATE_DIR="$(cd "$(dirname "$0")" && pwd)"
BIN_OUT="$(cd "$CRATE_DIR/../.." && pwd)/lab/oracle_bench/bin"
mkdir -p "$HOME/.local/bin" "$BIN_OUT"

echo "==> Running unit tests..."
cargo test --manifest-path "$CRATE_DIR/Cargo.toml"

echo "==> Building native macOS release..."
cargo build --release --manifest-path "$CRATE_DIR/Cargo.toml"
cp "$CRATE_DIR/target/release/onto-oracle" "$HOME/.local/bin/onto-oracle"
chmod +x "$HOME/.local/bin/onto-oracle"
ln -sf "$HOME/.local/bin/onto-oracle" "$HOME/.local/bin/onto-research"
cp "$CRATE_DIR/onto_mcp.py" "$HOME/.local/bin/onto-oracle-mcp"
chmod +x "$HOME/.local/bin/onto-oracle-mcp"
echo "    installed: $HOME/.local/bin/onto-oracle + $HOME/.local/bin/onto-research + $HOME/.local/bin/onto-oracle-mcp"

if [[ "${1:-}" != "--host-only" ]] && command -v docker >/dev/null 2>&1; then
  echo "==> Building static Linux amd64 binary (offline cache; runs on amd64 & arm64 via Rosetta)..."
  docker run --rm --pull=never --platform linux/amd64 \
    -v "$CRATE_DIR:/src:ro" -v "$BIN_OUT:/out" rust:1-alpine \
    sh -c 'rustc -O -C target-feature=+crt-static /src/src/main.rs -o /out/onto-oracle-linux-amd64'
  if docker run --rm --pull=never --platform linux/arm64 \
    -v "$CRATE_DIR:/src:ro" -v "$BIN_OUT:/out" rust:1-alpine \
    sh -c 'rustc -O -C target-feature=+crt-static /src/src/main.rs -o /out/onto-oracle-linux-arm64' 2>/dev/null; then
    echo "    built native linux/arm64 binary"
  else
    rm -f "$BIN_OUT/onto-oracle-linux-arm64"
    echo "    WARNING: linux/arm64 rust:1-alpine image not cached; skipped arm64 build (refusing to copy amd64 bytes as arm64)" >&2
  fi
  ls -lh "$BIN_OUT"/onto-oracle-linux-*
  file "$BIN_OUT"/onto-oracle-linux-* || true
fi

if [[ "${1:-}" == "--self-check" || "${2:-}" == "--self-check" ]]; then
  echo "==> Running Step-5 Self-Reflexive Closure Gate on onto-oracle itself..."
  TMP_VAULT="/tmp/onto_self_check_$$.onto"
  trap 'rm -f "$TMP_VAULT" "$TMP_VAULT.lock"' EXIT
  "$HOME/.local/bin/onto-oracle" --state "$TMP_VAULT" init "$CRATE_DIR"
  "$HOME/.local/bin/onto-oracle" --state "$TMP_VAULT" check --cmd "cargo test --manifest-path $CRATE_DIR/Cargo.toml --quiet"
fi
echo "==> ALL_DONE"
