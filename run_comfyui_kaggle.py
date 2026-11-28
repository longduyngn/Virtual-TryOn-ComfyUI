#!/usr/bin/env python3
"""Kaggle & local runner for ComfyUI + FastAPI Virtual Try-On + Cloudflare Tunnels."""

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import requests

REPO_DIR = Path(__file__).resolve().parent

QWEN_MODELS = [
    ("diffusion_models", "qwen_image_edit_2509_fp8_e4m3fn.safetensors"),
    ("text_encoders", "qwen_2.5_vl_7b_fp8_scaled.safetensors"),
    ("vae", "qwen_image_vae.safetensors"),
    ("loras", "Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16.safetensors"),
]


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


def link_models(comfy_dir: Path, input_root: Path) -> None:
    """Recursively scan input_root for Qwen models and symlink them into ComfyUI."""
    if not input_root.exists():
        print(f"Note: {input_root} does not exist. Skipping Kaggle dataset symlink.")
        return

    print(f"Scanning {input_root} for Qwen-Image-Edit models...")
    for folder, filename in QWEN_MODELS:
        target_dir = comfy_dir / "models" / folder
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / filename

        found_src = next((p for p in input_root.glob(f"**/{filename}") if p.is_file()), None)
        if not found_src:
            # Also check local repo qwen_models fallback
            local_fallback = REPO_DIR / "qwen_models" / folder / filename
            if local_fallback.is_file():
                found_src = local_fallback

        if found_src:
            if target_path.is_symlink() or target_path.exists():
                target_path.unlink()
            os.symlink(str(found_src), str(target_path))
            print(f"Linked {filename} -> {found_src}")
        else:
            print(f"Warning: {filename} not found in {input_root}")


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


def main() -> None:
    print("=== Virtual Try-On Kaggle Runner (ComfyUI + FastAPI + Cloudflare) ===")
    is_kaggle = os.path.exists("/kaggle/working")
    working_dir = Path("/kaggle/working") if is_kaggle else REPO_DIR
    comfy_dir = working_dir / "ComfyUI"

    # 1. Clone ComfyUI & custom nodes
    if not comfy_dir.exists():
        run_cmd(["git", "clone", "https://github.com/comfyanonymous/ComfyUI.git"], cwd=working_dir)

    custom_nodes_dir = comfy_dir / "custom_nodes"
    edit_utils_dir = custom_nodes_dir / "ComfyUI-EditUtils"
    if not edit_utils_dir.exists():
        run_cmd(["git", "clone", "https://github.com/lrzjason/ComfyUI-EditUtils.git"], cwd=custom_nodes_dir)

    # 2. Install dependencies
    run_cmd([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], cwd=comfy_dir)
    run_cmd([sys.executable, "-m", "pip", "install", "-q", "-r", str(REPO_DIR / "requirements.txt")])
    run_cmd([
        sys.executable, "-m", "pip", "install", "-q",
        "transformers>=4.45.0", "accelerate", "qwen-vl-utils", "einops", "diffusers",
    ])

    # 3. Copy sample assets & default UI workflow from repo
    comfy_input_dir = comfy_dir / "input"
    comfy_input_dir.mkdir(parents=True, exist_ok=True)
    for asset in (REPO_DIR / "assets").glob("*"):
        if asset.is_file():
            shutil.copy2(asset, comfy_input_dir / asset.name)

    from PIL import Image
    black_path = comfy_input_dir / "black.png"
    if not black_path.exists():
        Image.new("RGB", (1024, 1024), color="black").save(black_path)

    user_workflows_dir = comfy_dir / "user" / "default" / "workflows"
    user_workflows_dir.mkdir(parents=True, exist_ok=True)
    ui_workflow = REPO_DIR / "workflows" / "Virtual_TryOn.json"
    if ui_workflow.exists():
        shutil.copy2(ui_workflow, user_workflows_dir / "Virtual_TryOn.json")
        shutil.copy2(ui_workflow, user_workflows_dir / "default.json")

    # 4. Symlink models
    link_models(comfy_dir, Path("/kaggle/input"))

    # 5. Start ComfyUI backend
    comfy_cmd = [
        sys.executable, "main.py",
        "--listen", "127.0.0.1",
        "--port", "8188",
        "--fp8_e4m3fn-text-enc",
        "--fp8_e4m3fn-unet",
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

    # 7. Start Cloudflare Tunnels for both API & ComfyUI Web UI
    cf_binary = ensure_cloudflared(working_dir)
    ui_tunnel_proc, ui_url = start_cloudflared_tunnel(
        cf_binary, "http://127.0.0.1:8188", working_dir / "cloudflared_ui.log"
    )
    api_tunnel_proc, api_url = start_cloudflared_tunnel(
        cf_binary, "http://127.0.0.1:8000", working_dir / "cloudflared_api.log"
    )

    print("\n" + "=" * 70)
    print("VIRTUAL TRY-ON SERVICES ARE RUNNING")
    print(f"  ComfyUI Web UI : {ui_url or 'Failed (check cloudflared_ui.log)'}")
    print(f"  Try-On API URL : {api_url or 'Failed (check cloudflared_api.log)'}")
    if api_url:
        print(f"  Swagger Docs   : {api_url}/docs")
        print("\nExample API call (returns result.png):")
        print(
            f'  curl -X POST "{api_url}/tryon" '
            '-F "person_image=@assets/mau.jpg" '
            '-F "garment_image=@assets/ao1.jpg" '
            '--output result.png'
        )
    print("=" * 70 + "\n")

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
