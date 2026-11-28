"""Programmatic ComfyUI HTTP client for the Qwen-Image-Edit Virtual Try-On workflow."""

import copy
import json
import random
import time
from pathlib import Path
from typing import Any, Optional

import requests

DEFAULT_WORKFLOW_PATH = Path(__file__).resolve().parent / "workflows" / "tryon_api_workflow.json"


class ComfyTryOnClient:
    """Client for submitting Virtual Try-On jobs to a running ComfyUI server."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8188",
        workflow_path: Path | str = DEFAULT_WORKFLOW_PATH,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.workflow_path = Path(workflow_path)
        if not self.workflow_path.exists():
            raise FileNotFoundError(f"API workflow not found: {self.workflow_path}")
        with self.workflow_path.open("r", encoding="utf-8") as f:
            self._base_workflow: dict[str, Any] = json.load(f)

    def is_ready(self, timeout: float = 5.0) -> bool:
        """Return True if the ComfyUI server is reachable."""
        try:
            resp = requests.get(f"{self.base_url}/system_stats", timeout=timeout)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def upload_image_bytes(
        self,
        image_bytes: bytes,
        filename: str,
        content_type: str = "image/png",
    ) -> str:
        """Upload image bytes to ComfyUI's input directory and return the stored filename."""
        resp = requests.post(
            f"{self.base_url}/upload/image",
            files={"image": (filename, image_bytes, content_type)},
            data={"overwrite": "true"},
            timeout=30,
        )
        resp.raise_for_status()
        payload = resp.json()
        name = payload.get("name")
        if not name:
            raise RuntimeError(f"Unexpected upload response from ComfyUI: {payload}")
        return name

    def submit_prompt(self, api_prompt: dict[str, Any]) -> str:
        """Submit an API-format workflow prompt to ComfyUI and return its prompt_id."""
        resp = requests.post(
            f"{self.base_url}/prompt",
            json={"prompt": api_prompt},
            timeout=30,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"ComfyUI /prompt error ({resp.status_code}): {resp.text}")
        prompt_id = resp.json().get("prompt_id")
        if not prompt_id:
            raise RuntimeError(f"Missing prompt_id in ComfyUI response: {resp.text}")
        return prompt_id

    def wait_for_result(
        self,
        prompt_id: str,
        timeout: int = 300,
        poll_interval: float = 1.5,
    ) -> dict[str, Any]:
        """Poll ComfyUI /history/{prompt_id} until execution finishes or errors."""
        deadline = time.time() + timeout
        history_url = f"{self.base_url}/history/{prompt_id}"

        while time.time() < deadline:
            try:
                resp = requests.get(history_url, timeout=10)
                if resp.status_code == 200:
                    data = resp.json()
                    if prompt_id in data:
                        entry = data[prompt_id]
                        status = entry.get("status", {})
                        if status.get("status_str") == "error":
                            raise RuntimeError(f"ComfyUI execution failed: {status}")
                        return entry
            except requests.RequestException:
                pass
            time.sleep(poll_interval)

        raise TimeoutError(f"ComfyUI inference timed out after {timeout}s (prompt_id={prompt_id}).")

    def download_output_image(
        self,
        filename: str,
        subfolder: str = "",
        image_type: str = "output",
    ) -> bytes:
        """Download a generated image from ComfyUI /view endpoint."""
        resp = requests.get(
            f"{self.base_url}/view",
            params={"filename": filename, "subfolder": subfolder, "type": image_type},
            timeout=60,
        )
        resp.raise_for_status()
        return resp.content

    def run_tryon(
        self,
        person_bytes: bytes,
        person_filename: str,
        garment_bytes: bytes,
        garment_filename: str,
        garment_detail_bytes: Optional[bytes] = None,
        garment_detail_filename: Optional[str] = None,
        prompt: Optional[str] = None,
        negative_prompt: Optional[str] = None,
        steps: int = 4,
        seed: int = -1,
        cfg: float = 1.0,
        denoise: float = 1.0,
        timeout: int = 300,
    ) -> tuple[bytes, dict[str, Any]]:
        """Execute end-to-end virtual try-on and return (png_bytes, metadata)."""
        start_time = time.time()
        resolved_seed = random.randint(0, 2**32 - 1) if seed < 0 else seed

        person_name = self.upload_image_bytes(person_bytes, person_filename)
        garment_name = self.upload_image_bytes(garment_bytes, garment_filename)
        if garment_detail_bytes is not None:
            detail_name = self.upload_image_bytes(
                garment_detail_bytes,
                garment_detail_filename or "garment_detail.png",
            )
        else:
            detail_name = garment_name

        workflow = copy.deepcopy(self._base_workflow)
        workflow["78"]["inputs"]["image"] = person_name
        workflow["120"]["inputs"]["image"] = garment_name
        workflow["121"]["inputs"]["image"] = detail_name

        if prompt:
            workflow["111"]["inputs"]["prompt"] = prompt
        if negative_prompt:
            workflow["110"]["inputs"]["prompt"] = negative_prompt

        sampler_inputs = workflow["3"]["inputs"]
        sampler_inputs["seed"] = resolved_seed
        sampler_inputs["steps"] = steps
        sampler_inputs["cfg"] = cfg
        sampler_inputs["denoise"] = denoise

        prompt_id = self.submit_prompt(workflow)
        history = self.wait_for_result(prompt_id, timeout=timeout)

        for node_output in history.get("outputs", {}).values():
            images = node_output.get("images", [])
            if images:
                img_meta = images[0]
                img_bytes = self.download_output_image(
                    filename=img_meta["filename"],
                    subfolder=img_meta.get("subfolder", ""),
                    image_type=img_meta.get("type", "output"),
                )
                elapsed = round(time.time() - start_time, 2)
                return img_bytes, {
                    "prompt_id": prompt_id,
                    "seed": resolved_seed,
                    "steps": steps,
                    "elapsed_seconds": elapsed,
                    "filename": img_meta["filename"],
                }

        raise RuntimeError(f"No output images produced by ComfyUI for prompt_id={prompt_id}.")
