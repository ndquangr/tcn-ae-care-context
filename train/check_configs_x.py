"""Config checks used by run_x.py: after x3_select.py has written the per-farm X3F configs, `check_x3f` verifies that each
written config equals (body) the search config of the selected optimizer and that its sha256 matches the optimizers json.

(Subset of the pre-flight checker of the private working repository; the other checks compared the package with a
server copy and are not meaningful here.)
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import x_def as X  # noqa: E402
import gen_configs_x as GX  # noqa: E402

failures: list[str] = []


warnings: list[str] = []


def check(cond: bool, msg: str, quiet: bool = False, warn_only: bool = False) -> None:
    global ok_count
    if not cond and warn_only:
        warnings.append(msg)
        print(f"  WARN {msg}")
        return
    if cond:
        ok_count += 1
        if not quiet:
            print(f"  OK   {msg}")
    else:
        failures.append(msg)
        print(f"  FAIL {msg}")


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()




def expected_changed(spec: dict, farm: str) -> set[str]:
    base = GX.load_base(farm)["train"]["autoencoder"]["params"]
    return {X.P + X.KEYMAP[k] for k in X.KEYMAP if base[X.KEYMAP[k]] != spec[k]}


def check_x3f(x3f_root: Path, quiet: bool = False) -> None:
    """[10] used by run_x.py after x3_select wrote the X3F configs."""
    for ep in X.x3_endpoints():
        sel = x3f_root / f"X3F_{ep}_optimizers.json"
        if not sel.exists():
            print(f"  SKIP X3F_{ep}: {sel.name} not written yet")
            continue
        opt = json.loads(sel.read_text())
        cdir = Path(opt["config_dir"])
        for farm in X.FARMS:
            lr, b = opt["per_farm"][farm]["lr"], opt["per_farm"][farm]["batch"]
            src = X.CONFIG_ROOT / X.x3s_config_name(ep, lr, b) / f"windfarm_{farm}_{X.lr_tag(lr)}_batch{b}.yaml"
            dst = cdir / f"windfarm_{farm}{opt['suffix']}.yaml"
            good = dst.is_file() and GX.body(dst.read_text()) == GX.body(src.read_text())
            check(good, f"X3F_{ep} farm {farm}: body == {src.parent.name}/{src.name} (lr={lr}, batch={b})", quiet)
            if dst.is_file():
                check(sha(dst) == opt["per_farm"][farm]["sha256"], f"X3F_{ep} farm {farm}: sha256 == optimizers.json", quiet)
