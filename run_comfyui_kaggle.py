#!/usr/bin/env python3
"""Kaggle & local runner for FLUX.2 [klein] ComfyUI + FastAPI Virtual Try-On + Cloudflare Tunnels."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import requests

from download_models import download_variant
from model_registry import ALL_KNOWN_MODEL_FILES, DEFAULT_VARIANT, FLUX2_KLEIN_VARIANTS, resolve_pair

REPO_DIR = Path(__file__).resolve().parent


def run_cmd(args: list[str], cwd: Optional[Path] = None) -> int:
    """Run a command and stream its output to stdout."""
    print(f"Executing: {' '.join(args)}")
    process = subprocess.Popen(
        args,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert process.stdout is not None
    for line in iter(process.stdout.readline, ""):
        print(line, end="")
    process.stdout.close()
    code = process.wait()
    if code != 0:
        print(f"Warning: command exited with code {code}")
    return code


def link_models(comfy_dir: Path, search_roots: list[Path]) -> dict[str, list[str]]:
    """Scan search_roots for FLUX.2 Klein models and symlink them into ComfyUI/models."""
    linked: dict[str, list[str]] = {
        "diffusion_models": [],
        "text_encoders": [],
        "vae": [],
    }

    existing_roots = [r for r in search_roots if r.exists()]
    if not existing_roots:
        print("No local or Kaggle input model directories found yet.")
        return linked

    print(f"Scanning for FLUX.2 Klein models in: {[str(r) for r in existing_roots]}")
    for folder, filename in ALL_KNOWN_MODEL_FILES:
        target_dir = comfy_dir / "models" / folder
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / filename

        found_src = None
        for root in existing_roots:
            found_src = next((p for p in root.glob(f"**/{filename}") if p.is_file()), None)
            if found_src:
                break

        if found_src:
            if target_path.is_symlink() or target_path.exists():
                target_path.unlink()
            os.symlink(str(found_src), str(target_path))
            print(f"Linked {folder}/{filename} -> {found_src}")
            if folder in linked:
                linked[folder].append(filename)
        elif target_path.is_file():
            if folder in linked:
                linked[folder].append(filename)

    return linked


def has_complete_pair(linked: dict[str, list[str]]) -> Optional[dict[str, object]]:
    """Return resolved pair if at least one valid (UNet, Qwen3 encoder, VAE) tuple exists."""
    try:
        return resolve_pair(
            available_unets=linked.get("diffusion_models", []),
            available_clips=linked.get("text_encoders", []),
            available_vaes=linked.get("vae", []),
        )
    except ValueError:
        return None


def patch_ui_workflow_defaults(workflow_path: Path, pair: dict[str, object]) -> None:
    """Update nodes 10, 11, 12, 42, 44 in UI workflow JSON to match detected model pair."""
    with workflow_path.open("r", encoding="utf-8") as f:
        wf = json.load(f)

    for node in wf.get("nodes", []):
        nid = node.get("id")
        if nid == 10:
            node["widgets_values"] = [pair["unet_name"], "default"]
        elif nid == 11:
            node["widgets_values"] = [pair["clip_name"], "flux2", "default"]
        elif nid == 12:
            node["widgets_values"] = [pair["vae_name"]]
        elif nid == 42:
            vals = node.get("widgets_values", [4, 1024, 1024])
            vals[0] = pair["default_steps"]
            node["widgets_values"] = vals
        elif nid == 44:
            node["widgets_values"] = [pair["default_cfg"]]

    with workflow_path.open("w", encoding="utf-8") as f:
        json.dump(wf, f, indent=2, ensure_ascii=False)


def wait_for_http(url: str, timeout: int = 180) -> bool:
    """Poll an HTTP endpoint until it returns 200 or timeout expires."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if requests.get(url, timeout=3).status_code == 200:
                return True
        except requests.RequestException:
            pass
        time.sleep(2)
    return False


def ensure_cloudflared(working_dir: Path) -> Path:
    """Download cloudflared Linux amd64 binary if not already present."""
    cf_binary = working_dir / "cloudflared"
    if not cf_binary.exists():
        print("Downloading cloudflared...")
        run_cmd([
            "wget",
            "-q",
            "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
            "-O",
            str(cf_binary),
        ])
        run_cmd(["chmod", "+x", str(cf_binary)])
    return cf_binary


def start_cloudflared_tunnel(
    cf_binary: Path,
    target_url: str,
    log_path: Path,
) -> tuple[subprocess.Popen[str], Optional[str]]:
    """Start a Cloudflare quick tunnel for target_url and parse its public HTTPS URL."""
    if log_path.exists():
        log_path.unlink()

    log_fh = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [str(cf_binary), "tunnel", "--url", target_url],
        stdout=subprocess.DEVNULL,
        stderr=log_fh,
        text=True,
    )

    tunnel_url = None
    for _ in range(30):
        time.sleep(1)
        if log_path.exists():
            match = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", log_path.read_text())
            if match:
                tunnel_url = match.group(0)
                break
    return proc, tunnel_url


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FLUX.2 Klein ComfyUI + FastAPI + Cloudflare Tunnels.")
    parser.add_argument(
        "--variant",
        type=str,
        choices=list(FLUX2_KLEIN_VARIANTS.keys()),
        default=DEFAULT_VARIANT,
        help=f"Fallback variant to download if no complete model pair is found (default: {DEFAULT_VARIANT})",
    )
    parser.add_argument(
        "--no-auto-download",
        action="store_true",
        help="Do not automatically download models if missing from /kaggle/input or local folder.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("=== Virtual Try-On Kaggle Runner (FLUX.2 Klein + FastAPI + Cloudflare) ===")
    is_kaggle = os.path.exists("/kaggle/working")
    working_dir = Path("/kaggle/working") if is_kaggle else REPO_DIR
    comfy_dir = working_dir / "ComfyUI"

    # 1. Clone or update ComfyUI (latest master required for FLUX.2 Klein nodes)
    if not comfy_dir.exists():
        run_cmd(["git", "clone", "https://github.com/comfyanonymous/ComfyUI.git"], cwd=working_dir)
    else:
        print("Updating existing ComfyUI installation for latest FLUX.2 nodes...")
        run_cmd(["git", "pull", "--ff-only"], cwd=comfy_dir)

    # 2. Install dependencies
    run_cmd([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], cwd=comfy_dir)
    run_cmd([sys.executable, "-m", "pip", "install", "-q", "-r", str(REPO_DIR / "requirements.txt")])
    run_cmd([sys.executable, "-m", "pip", "install", "-q", "accelerate", "sentencepiece", "safetensors"])

    # 3. Scan & symlink models (auto-download default klein-4b-fp8 if missing)
    search_roots = [
        Path("/kaggle/input"),
        working_dir / "flux2_models",
        REPO_DIR / "flux2_models",
    ]
    linked = link_models(comfy_dir, search_roots)
    active_pair = has_complete_pair(linked)

    if active_pair is None and not args.no_auto_download:
        print(f"No complete FLUX.2 Klein model pair found. Auto-downloading '{args.variant}'...")
        download_variant(variant=args.variant, base_dir=working_dir / "flux2_models")
        linked = link_models(comfy_dir, search_roots)
        active_pair = has_complete_pair(linked)

    if active_pair is None:
        print("Warning: No complete FLUX.2 Klein (UNet + Qwen3 + VAE) pair available yet.")
    else:
        print(
            f"Active default model pair: UNet={active_pair['unet_name']} | "
            f"CLIP={active_pair['clip_name']} | VAE={active_pair['vae_name']}"
        )

    # 4. Copy sample assets & clean UI workflow from repo
    comfy_input_dir = comfy_dir / "input"
    comfy_input_dir.mkdir(parents=True, exist_ok=True)
    for asset in (REPO_DIR / "assets").glob("*"):
        if asset.is_file():
            shutil.copy2(asset, comfy_input_dir / asset.name)

    user_workflows_dir = comfy_dir / "user" / "default" / "workflows"
    user_workflows_dir.mkdir(parents=True, exist_ok=True)
    ui_workflow = REPO_DIR / "workflows" / "Flux2_Klein_TryOn_UI.json"
    if ui_workflow.exists():
        dst_ui = user_workflows_dir / "Flux2_Klein_TryOn_UI.json"
        dst_default = user_workflows_dir / "default.json"
        shutil.copy2(ui_workflow, dst_ui)
        shutil.copy2(ui_workflow, dst_default)
        if active_pair is not None:
            patch_ui_workflow_defaults(dst_ui, active_pair)
            patch_ui_workflow_defaults(dst_default, active_pair)

    # 5. Start ComfyUI backend
    comfy_cmd = [
        sys.executable, "main.py",
        "--listen", "127.0.0.1",
        "--port", "8188",
        "--enable-cors-header", "*",
    ]
    print("Starting ComfyUI server on http://127.0.0.1:8188 ...")
    comfy_proc = subprocess.Popen(comfy_cmd, cwd=str(comfy_dir))

    if not wait_for_http("http://127.0.0.1:8188/system_stats", timeout=180):
        print("Warning: ComfyUI did not respond within 180s; check ComfyUI logs.")

    # 6. Start FastAPI REST server
    api_env = os.environ.copy()
    api_env["COMFYUI_URL"] = "http://127.0.0.1:8188"
    api_env["API_PORT"] = "8000"
    print("Starting FastAPI Try-On server on http://127.0.0.1:8000 ...")
    api_proc = subprocess.Popen(
        [sys.executable, str(REPO_DIR / "api_server.py")],
        cwd=str(REPO_DIR),
        env=api_env,
    )
    wait_for_http("http://127.0.0.1:8000/health", timeout=30)

    # 7. Start Cloudflare Tunnels for both ComfyUI Web UI & FastAPI
    cf_binary = ensure_cloudflared(working_dir)
    ui_tunnel_proc, ui_url = start_cloudflared_tunnel(
        cf_binary, "http://127.0.0.1:8188", working_dir / "cloudflared_ui.log"
    )
    api_tunnel_proc, api_url = start_cloudflared_tunnel(
        cf_binary, "http://127.0.0.1:8000", working_dir / "cloudflared_api.log"
    )

    print("\n" + "=" * 72)
    print("FLUX.2 KLEIN VIRTUAL TRY-ON SERVICES ARE RUNNING")
    print(f"  ComfyUI Web UI : {ui_url or 'Failed (check cloudflared_ui.log)'}")
    print(f"  Try-On API URL : {api_url or 'Failed (check cloudflared_api.log)'}")
    if api_url:
        print(f"  Swagger Docs   : {api_url}/docs")
        print(f"  Models Info    : {api_url}/models")
        print("\nExample API call (returns result.png):")
        print(
            f'  curl -X POST "{api_url}/tryon" '
            '-F "person_image=@assets/mau.jpg" '
            '-F "garment_image=@assets/ao1.jpg" '
            '--output result.png'
        )
    print("=" * 72 + "\n")

    try:
        comfy_proc.wait()
    except KeyboardInterrupt:
        print("Shutting down servers and Cloudflare tunnels...")
    finally:
        for proc in (api_tunnel_proc, ui_tunnel_proc, api_proc, comfy_proc):
            if proc and proc.poll() is None:
                proc.terminate()
        print("All processes stopped.")


if __name__ == "__main__":
    main()
