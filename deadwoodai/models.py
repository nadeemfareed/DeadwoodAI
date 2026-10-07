from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path
from typing import Dict


DEFAULT_MODEL = "vit_h"

MODEL_REGISTRY: Dict[str, dict] = {
    "vit_h": {
        "backend": "sam1",
        "display_name": "SAM ViT-H",
        "filename": "sam_vit_h_4b8939.pth",
        "url": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
        "sha256": "a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e",
        "validated_default": True,
    },
    "vit_l": {
        "backend": "sam1",
        "display_name": "SAM ViT-L",
        "filename": "sam_vit_l_0b3195.pth",
        "url": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth",
        "validated_default": False,
    },
    "vit_b": {
        "backend": "sam1",
        "display_name": "SAM ViT-B",
        "filename": "sam_vit_b_01ec64.pth",
        "url": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
        "validated_default": False,
    },
}


def get_model_dir() -> Path:
    override = os.environ.get("DEADWOODAI_MODEL_DIR")
    if override:
        return Path(override).expanduser().resolve()

    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA")
        if base:
            return Path(base) / "DeadwoodAI" / "models"

    return Path.home() / ".cache" / "deadwoodai" / "models"


def get_model_info(model: str = DEFAULT_MODEL) -> dict:
    key = str(model).strip().lower()
    if key not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{model}'. Available models: "
            + ", ".join(sorted(MODEL_REGISTRY))
        )
    return MODEL_REGISTRY[key]


def get_model_path(model: str = DEFAULT_MODEL) -> Path:
    info = get_model_info(model)
    return get_model_dir() / info["filename"]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def model_status(model: str = DEFAULT_MODEL) -> dict:
    info = get_model_info(model)
    path = get_model_path(model)

    exists = path.exists() and path.is_file()
    size_bytes = path.stat().st_size if exists else 0

    return {
        "model": model,
        "backend": info["backend"],
        "display_name": info["display_name"],
        "path": path,
        "installed": bool(exists and size_bytes > 0),
        "size_bytes": size_bytes,
        "validated_default": bool(info.get("validated_default", False)),
    }


def download_model(
    model: str = DEFAULT_MODEL,
    force: bool = False,
) -> Path:
    """Download and verify a managed SAM checkpoint before installation."""
    info = get_model_info(model)
    path = get_model_path(model)
    expected = info.get("sha256")

    path.parent.mkdir(parents=True, exist_ok=True)

    # Never trust an existing managed checkpoint merely because it exists.
    if path.exists() and path.stat().st_size > 0 and not force:
        if not expected:
            raise RuntimeError(
                f"No expected SHA256 is pinned for {info['display_name']}."
            )

        digest = file_sha256(path)

        if digest.lower() == expected.lower():
            print(
                f"[OK] SAM checkpoint already installed and verified: {path}"
            )
            return path

        print(
            "[WARN] Existing SAM checkpoint failed SHA256 verification; "
            "downloading a verified replacement."
        )

    tmp_path = path.with_suffix(path.suffix + ".part")

    if tmp_path.exists():
        tmp_path.unlink()

    def reporthook(block_num: int, block_size: int, total_size: int) -> None:
        if total_size > 0:
            downloaded = block_num * block_size
            pct = min(100.0, downloaded * 100.0 / total_size)
            print(
                f"\r[INFO] Downloading {info['display_name']}... "
                f"{pct:5.1f}%",
                end="",
                flush=True,
            )

    print(f"[INFO] SAM model : {info['display_name']}")
    print(f"[INFO] Source    : {info['url']}")

    try:
        urllib.request.urlretrieve(
            info["url"],
            str(tmp_path),
            reporthook=reporthook,
        )
        print()

        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            raise RuntimeError(
                f"SAM checkpoint download failed or produced an empty file: "
                f"{tmp_path}"
            )

        if not expected:
            raise RuntimeError(
                f"No expected SHA256 is pinned for {info['display_name']}; "
                "refusing to install an unverified checkpoint."
            )

        print("[INFO] Verifying SHA256...")
        digest = file_sha256(tmp_path)

        if digest.lower() != expected.lower():
            raise RuntimeError(
                "SAM checkpoint checksum mismatch. "
                f"Expected {expected}, got {digest}."
            )

        # Promote only a verified temporary file.
        tmp_path.replace(path)

    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    print("[OK] SHA256 verified")
    print(f"[OK] SAM checkpoint installed: {path}")
    return path

def verify_model(model: str = DEFAULT_MODEL) -> dict:
    status = model_status(model)
    path = status["path"]

    if not status["installed"]:
        return {
            **status,
            "verified": False,
            "sha256": None,
            "reason": "model not installed",
        }

    digest = file_sha256(path)
    info = get_model_info(model)
    expected = info.get("sha256")

    if not expected:
        return {
            **status,
            "verified": False,
            "sha256": digest,
            "expected_sha256": None,
            "reason": "no expected SHA256 is pinned for this model",
        }

    verified = digest.lower() == expected.lower()

    return {
        **status,
        "verified": verified,
        "sha256": digest,
        "expected_sha256": expected,
        "reason": (
            "SHA256 matches expected checkpoint"
            if verified
            else "SHA256 does not match expected checkpoint"
        ),
    }


def resolve_model_path(
    model: str = DEFAULT_MODEL,
    auto_download: bool = True,
) -> Path:
    """Resolve a managed SAM checkpoint and require checksum verification."""
    path = get_model_path(model)
    info = get_model_info(model)
    expected = info.get("sha256")

    if path.exists() and path.stat().st_size > 0:
        if not expected:
            raise RuntimeError(
                f"No expected SHA256 is pinned for {info['display_name']}."
            )

        digest = file_sha256(path)

        if digest.lower() == expected.lower():
            return path

        if not auto_download:
            raise RuntimeError(
                f"Managed SAM checkpoint failed SHA256 verification: {path}"
            )

        print(
            "[WARN] Managed SAM checkpoint failed SHA256 verification; "
            "downloading a verified replacement."
        )
        return download_model(model=model, force=True)

    if not auto_download:
        raise FileNotFoundError(
            f"DeadwoodAI SAM checkpoint is not installed: {path}\n"
            f"Run: deadwoodai sam-model download --model {model}"
        )

    return download_model(model=model)

def resolve_sam_checkpoint(cfg: dict) -> str:
    """
    Resolve the SAM checkpoint specified by a DeadwoodAI configuration.

    An explicit sam_checkpoint path is preserved for backward compatibility.
    AUTO or an empty value resolves model_type through the central DeadwoodAI
    model manager and downloads the checkpoint if it is not installed.
    """
    model_type = str(cfg.get("model_type", DEFAULT_MODEL)).strip().lower()
    sam_checkpoint = str(cfg.get("sam_checkpoint", "AUTO")).strip()

    if model_type not in MODEL_REGISTRY:
        raise ValueError(
            f"Unsupported model_type='{model_type}'. "
            f"Supported: {list(MODEL_REGISTRY.keys())}"
        )

    if sam_checkpoint and sam_checkpoint.upper() != "AUTO":
        ckpt_path = Path(sam_checkpoint).expanduser().resolve()
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"SAM checkpoint not found: {ckpt_path}\n"
                "Set sam_checkpoint to AUTO to use the DeadwoodAI model manager."
            )
        return str(ckpt_path)

    ckpt_path = resolve_model_path(
        model=model_type,
        auto_download=True,
    )

    print(f"[INFO] Using DeadwoodAI SAM checkpoint: {ckpt_path}")
    return str(ckpt_path)


def export_model(destination: str | Path, model: str = DEFAULT_MODEL) -> Path:
    """Copy a verified managed model into a portable migration location."""
    import shutil
    src = get_model_path(model)
    verification = verify_model(model)
    if not verification.get("verified"):
        raise RuntimeError(
            f"Refusing to export unverified model: {src} ({verification.get('reason')})"
        )
    destination = Path(destination).expanduser().resolve()
    if destination.suffix.lower() == ".pth":
        out = destination
    else:
        out = destination / get_model_info(model)["filename"]
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, out)
    if file_sha256(out).lower() != verification["sha256"].lower():
        out.unlink(missing_ok=True)
        raise RuntimeError("Exported model checksum mismatch")
    return out


def import_model(source: str | Path, model: str = DEFAULT_MODEL) -> Path:
    """Import and verify a checkpoint into the managed DeadwoodAI model cache."""
    import shutil
    src = Path(source).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Model file not found: {src}")
    info = get_model_info(model)
    expected = info.get("sha256")
    digest = file_sha256(src)
    if expected and digest.lower() != expected.lower():
        raise RuntimeError(
            f"Model checksum mismatch for {src}. Expected {expected}, got {digest}."
        )
    dst = get_model_path(model)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".importing")
    shutil.copy2(src, tmp)
    tmp.replace(dst)
    return dst
