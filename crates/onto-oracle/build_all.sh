#!/usr/bin/env bash
# One-command build, test, install (~/.local/bin/onto-oracle), and offline static Linux cross-build.
set -euo pipefail

CRATE_DIR="$(cd "$(dirname "$0")" && pwd)"
CRATES_ROOT="$(cd "$CRATE_DIR/.." && pwd)"
BIN_OUT="$(cd "$CRATE_DIR/../.." && pwd)/lab/oracle_bench/bin"
mkdir -p "$HOME/.local/bin" "$BIN_OUT"

echo "==> Running unit & integration tests (onto-oracle-core + onto-oracle)..."
cargo test --manifest-path "$CRATES_ROOT/onto-oracle-core/Cargo.toml"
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
  echo "==> Building static Linux amd64 binary (offline cache; zero external crates)..."
  docker run --rm --pull=never --platform linux/amd64 \
    -v "$CRATES_ROOT:/crates:ro" -v "$BIN_OUT:/out" rust:1-alpine \
    sh -c 'RUSTFLAGS="-C target-feature=+crt-static" cargo build --offline --release --manifest-path /crates/onto-oracle/Cargo.toml --target-dir /tmp/linux-target && cp /tmp/linux-target/release/onto-oracle /out/onto-oracle-linux-amd64'
  if docker run --rm --pull=never --platform linux/arm64 \
    -v "$CRATES_ROOT:/crates:ro" -v "$BIN_OUT:/out" rust:1-alpine \
    sh -c 'RUSTFLAGS="-C target-feature=+crt-static" cargo build --offline --release --manifest-path /crates/onto-oracle/Cargo.toml --target-dir /tmp/linux-target && cp /tmp/linux-target/release/onto-oracle /out/onto-oracle-linux-arm64' 2>/dev/null; then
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
  "$HOME/.local/bin/onto-oracle" --state "$TMP_VAULT" init "$CRATES_ROOT/onto-oracle-core"
  "$HOME/.local/bin/onto-oracle" --state "$TMP_VAULT" check --cmd "cargo test --manifest-path $CRATE_DIR/Cargo.toml --quiet"
fi
echo "==> ALL_DONE"
