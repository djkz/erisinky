#!/usr/bin/env python3
"""Single source of truth for verified best-performing Inkling-2-Mini 4L VarLoop presets.

Import this from eval scripts (`eval_tb4_pi.py`, `eval_deepswe_pi.py`, etc.) so we NEVER
accidentally drop `+l17_ctrl`, `+fast_emit`, `+dyn_think`, `4L`, `--sheriff-lora`, or
underperforming `--effort` defaults.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path("/Users/tima/erisinky/experiments/erisinky-turbo-varloop")
MODELS_DIR = Path("/Users/tima/erisinky/models")

DEFAULT_MODEL = str(MODELS_DIR / "TML-d24-varloop-research-Q8_HYBRID.gguf")
DEFAULT_DSPARK = str(MODELS_DIR / "varloop-mtp.safetensors")

# Verified winning 4L adapters (held-out validated):
# - Sheriff Slot-1 (v3_s016): v3 6-lang 34/35 (97.1%, bugRec=100%, greenFP=8.3%, invHit=91.7%),
#   v1 64-item R=+1.340 (route=82.5%, greenFP=0.0%) — strictly dominates s032 on BOTH v3 and v1!
SHERIFF_4L_ILORA = str(ROOT / "runs/sheriff_4l_v3/ckpts/varloop_sheriff_4l_v3_s016.ilora")
# - Math/Single-file Slot-0: AIME25 30/30, lcb_mix30 27/30, math_code_gate 4/4
MATH_4L_ILORA = str(ROOT / "runs/round4c/ckpts/varloop_round4c_s012.ilora")

CORE_4L_ENGINE = (
    "4L+ws5p+dspark+loopcd:0.25+dyn_think"
    "+l17_ctrl:0.0:0.0:0.985:4096:0:4:512:64+fast_emit"
)

SWE_BEST_POLICY = (
    f"{CORE_4L_ENGINE}+tool+swe_pi+swe_oracle+swe_sheriff+swe_dyn_cap+exec_cap:2048"
)
MATH_BEST_POLICY = f"{CORE_4L_ENGINE}+tool"
CHAT_BEST_POLICY = "1L+ws5p+dspark"

PROFILES: dict[str, dict[str, object]] = {
    "swe": {
        "model": DEFAULT_MODEL,
        "dspark": DEFAULT_DSPARK,
        "policy": SWE_BEST_POLICY,
        "lora": "none",  # Clean 4L Base beats synthetic SFT builder on held-out SWE
        "sheriff_lora": SHERIFF_4L_ILORA,  # Preloaded Slot-1 (<0.001 ms hot-swap)
        "effort": "0.25",
        "ctx": 98304,
        "temp": 0.65,
        "mount_budget": 64000,
        "ikv_pack_loops": 1,
    },
    "math": {
        "model": DEFAULT_MODEL,
        "dspark": DEFAULT_DSPARK,
        "policy": MATH_BEST_POLICY,
        "lora": MATH_4L_ILORA,
        "sheriff_lora": "none",
        "effort": "0.50",
        "ctx": 65536,
        "temp": 0.0,
    },
    "chat": {
        "model": DEFAULT_MODEL,
        "dspark": DEFAULT_DSPARK,
        "policy": CHAT_BEST_POLICY,
        "lora": "none",
        "sheriff_lora": "none",
        "effort": "0.00",
        "ctx": 32768,
        "temp": 0.7,
    },
}


def resolve_policy(policy: str) -> str:
    alias = {
        "best_swe": SWE_BEST_POLICY,
        "swe": SWE_BEST_POLICY,
        "best_math": MATH_BEST_POLICY,
        "math": MATH_BEST_POLICY,
        "best_chat": CHAT_BEST_POLICY,
        "chat": CHAT_BEST_POLICY,
    }
    return alias.get(policy.strip(), policy)
