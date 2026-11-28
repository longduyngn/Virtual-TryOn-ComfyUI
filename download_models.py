#!/usr/bin/env python3
"""Download FLUX.2 [klein] 4B & family models for ComfyUI Virtual Try-On."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

from model_registry import DEFAULT_VARIANT, FLUX2_KLEIN_VARIANTS

try:
    from huggingface_hub import hf_hub_download, login
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"])
    from huggingface_hub import hf_hub_download, login


def _resolve_hf_token() -> Optional[str]:
    """Retrieve HF_TOKEN from environment or Kaggle Secrets if present."""
    for env_key in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_HUB_TOKEN"):
        val = os.environ.get(env_key)
        if val and val.strip():
            return val.strip()
    try:
        from kaggle_secrets import UserSecretsClient

        client = UserSecretsClient()
        for secret_key in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_HUB_TOKEN"):
            try:
                val = client.get_secret(secret_key)
                if val and val.strip():
                    return val.strip()
            except Exception:
                pass
    except ImportError:
        pass
    return None


def _default_output_dir() -> Path:
    if os.path.exists("/kaggle/working"):
        return Path("/kaggle/working/flux2_models")
    return Path(__file__).resolve().parent / "flux2_models"


def _cleanup_empty_parents(start_path: Path, stop_dir: Path) -> None:
    parent = start_path.parent
    while parent != stop_dir and stop_dir in parent.parents:
        try:
            if parent.exists() and not any(parent.iterdir()):
                parent.rmdir()
            else:
                break
        except OSError:
            break
        parent = parent.parent


def download_variant(variant: str = DEFAULT_VARIANT, base_dir: Optional[Path] = None) -> Path:
    """Download a FLUX.2 Klein variant (UNet + matching Qwen3 text encoder + VAE)."""
    if variant not in FLUX2_KLEIN_VARIANTS:
        raise ValueError(f"Unknown variant '{variant}'. Choose from: {list(FLUX2_KLEIN_VARIANTS.keys())}")

    spec = FLUX2_KLEIN_VARIANTS[variant]
    target_root = (base_dir or _default_output_dir()).resolve()
    target_root.mkdir(parents=True, exist_ok=True)

    hf_token = _resolve_hf_token()
    if hf_token:
        try:
            login(token=hf_token)
            print("Authenticated with Hugging Face token.")
        except Exception as exc:
            print(f"Warning: Hugging Face login failed ({exc}); continuing...")
    elif spec["gated"]:
        print(
            f"Warning: Variant '{variant}' uses a gated repo. Set HF_TOKEN (or Kaggle Secret HF_TOKEN) "
            "after accepting the license on Hugging Face."
        )

    print(f"=== Downloading {variant}: {spec['description']} ===")
    print(f"Destination directory: {target_root}")

    for component_key in ("diffusion", "text_encoder", "vae"):
        info = spec[component_key]
        dest_folder = target_root / info["folder"]
        dest_folder.mkdir(parents=True, exist_ok=True)
        dest_file = dest_folder / info["name"]

        if dest_file.exists():
            print(f"[skip] Already exists: {dest_file}")
            continue

        print(f"[download] {info['repo_id']} -> {info['filename']} (~{info['size_gb']} GB)")
        hf_hub_download(
            repo_id=info["repo_id"],
            filename=info["filename"],
            local_dir=str(dest_folder),
            local_dir_use_symlinks=False,
            token=hf_token,
        )

        downloaded_file = dest_folder / info["filename"]
        if downloaded_file.exists() and downloaded_file != dest_file:
            downloaded_file.rename(dest_file)
            _cleanup_empty_parents(downloaded_file, dest_folder)

        print(f"[ok] Saved to {dest_file}")

    return target_root


def parse_args() -> argparse.Namespace:
    variant_help = " | ".join(f"{k}: {v['description']}" for k, v in FLUX2_KLEIN_VARIANTS.items())
    parser = argparse.ArgumentParser(description="Download FLUX.2 Klein models for Virtual Try-On.")
    parser.add_argument(
        "--variant",
        type=str,
        choices=list(FLUX2_KLEIN_VARIANTS.keys()),
        default=DEFAULT_VARIANT,
        help=f"FLUX.2 Klein variant to download (default: {DEFAULT_VARIANT}). Options: {variant_help}",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Target directory (default: /kaggle/working/flux2_models on Kaggle or ./flux2_models locally)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = download_variant(variant=args.variant, base_dir=args.output_dir)
    print("\n=== Download Complete ===")
    print(f"Models stored in: {out_dir}")


if __name__ == "__main__":
    main()
