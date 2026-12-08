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
cp "$CRATE_DIR/onto_mcp.py" "$HOME/.local/bin/onto-oracle-mcp"
chmod +x "$HOME/.local/bin/onto-oracle-mcp"
echo "    installed: $HOME/.local/bin/onto-oracle + $HOME/.local/bin/onto-oracle-mcp"

if [[ "${1:-}" != "--host-only" ]] && command -v docker >/dev/null 2>&1; then
  echo "==> Building static Linux arm64 + amd64 binaries (offline cache)..."
  docker run --rm --pull=never --platform linux/arm64 \
    -v "$CRATE_DIR:/src:ro" -v "$BIN_OUT:/out" rust:1-alpine \
    sh -c 'rustc -O -C target-feature=+crt-static /src/src/main.rs -o /out/onto-oracle-linux-arm64'
  docker run --rm --pull=never --platform linux/amd64 \
    -v "$CRATE_DIR:/src:ro" -v "$BIN_OUT:/out" rust:1-alpine \
    sh -c 'rustc -O -C target-feature=+crt-static /src/src/main.rs -o /out/onto-oracle-linux-amd64'
  ls -lh "$BIN_OUT"/onto-oracle-linux-*
fi
echo "==> ALL_DONE"
