from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

STATE_DIRNAME = ".deadwoodai"
STATE_FILENAME = "state.json"


def get_state_path() -> Path:
    # Windows: C:\Users\<you>\.deadwoodai\state.json
    state_dir = Path.home() / STATE_DIRNAME
    state_dir.mkdir(parents=True, exist_ok=True)
    return state_dir / STATE_FILENAME


def load_state() -> Dict[str, Any]:
    p = get_state_path()
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_state(d: Dict[str, Any]) -> None:
    p = get_state_path()
    p.write_text(json.dumps(d, indent=2), encoding="utf-8")


def set_last_imagery_path(path: str) -> None:
    st = load_state()
    st["last_imagery_path"] = str(Path(path).resolve())
    save_state(st)


def get_last_imagery_path() -> Optional[str]:
    st = load_state()
    v = st.get("last_imagery_path")
    return str(v) if v else None