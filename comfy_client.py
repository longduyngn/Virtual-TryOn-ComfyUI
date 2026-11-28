"""Programmatic ComfyUI HTTP client for the FLUX.2 [klein] Virtual Try-On workflow."""

import copy
import json
import random
import time
from pathlib import Path
from typing import Any, Optional

import requests

from model_registry import resolve_pair

DEFAULT_WORKFLOW_PATH = Path(__file__).resolve().parent / "workflows" / "flux2_klein_tryon_api.json"


class ComfyTryOnClient:
    """Client for submitting FLUX.2 Klein Virtual Try-On jobs to a running ComfyUI server."""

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

    def _extract_combo_options(self, node_schema: dict[str, Any], field_name: str) -> list[str]:
        required = node_schema.get("input", {}).get("required", {})
        field = required.get(field_name)
        if isinstance(field, list) and field and isinstance(field[0], list):
            return [str(x) for x in field[0]]
        return []

    def get_installed_models(self, timeout: float = 10.0) -> dict[str, list[str]]:
        """Query ComfyUI /object_info for installed UNets, text encoders, and VAEs."""
        nodes_to_query = [
            ("UNETLoader", "unet_name", "diffusion_models"),
            ("CLIPLoader", "clip_name", "text_encoders"),
            ("VAELoader", "vae_name", "vae"),
        ]
        result: dict[str, list[str]] = {
            "diffusion_models": [],
            "text_encoders": [],
            "vae": [],
        }

        try:
            for node_name, field_name, out_key in nodes_to_query:
                resp = requests.get(f"{self.base_url}/object_info/{node_name}", timeout=timeout)
                if resp.status_code == 200:
                    data = resp.json()
                    if node_name in data:
                        result[out_key] = self._extract_combo_options(data[node_name], field_name)

            if all(result.values()):
                return result

            full_resp = requests.get(f"{self.base_url}/object_info", timeout=timeout)
            full_resp.raise_for_status()
            full_info = full_resp.json()
            for node_name, field_name, out_key in nodes_to_query:
                if not result[out_key] and node_name in full_info:
                    result[out_key] = self._extract_combo_options(full_info[node_name], field_name)
            return result
        except requests.RequestException as exc:
            raise RuntimeError(f"Failed to query ComfyUI installed models: {exc}") from exc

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
        variant: Optional[str] = None,
        prompt: Optional[str] = None,
        negative_prompt: Optional[str] = None,
        steps: Optional[int] = None,
        seed: int = -1,
        cfg: Optional[float] = None,
        megapixels: float = 1.0,
        timeout: int = 300,
    ) -> tuple[bytes, dict[str, Any]]:
        """Execute end-to-end FLUX.2 Klein virtual try-on and return (png_bytes, metadata)."""
        start_time = time.time()

        installed = self.get_installed_models()
        pair = resolve_pair(
            available_unets=installed["diffusion_models"],
            available_clips=installed["text_encoders"],
            available_vaes=installed["vae"],
            requested_variant=variant,
        )

        actual_steps = steps if steps is not None else pair["default_steps"]
        actual_cfg = cfg if cfg is not None else pair["default_cfg"]
        resolved_seed = random.randint(0, 2**32 - 1) if seed < 0 else seed

        person_name = self.upload_image_bytes(person_bytes, person_filename)
        garment_name = self.upload_image_bytes(garment_bytes, garment_filename)

        workflow = copy.deepcopy(self._base_workflow)
        workflow["10"]["inputs"]["unet_name"] = pair["unet_name"]
        workflow["11"]["inputs"]["clip_name"] = pair["clip_name"]
        workflow["12"]["inputs"]["vae_name"] = pair["vae_name"]

        workflow["20"]["inputs"]["image"] = person_name
        workflow["21"]["inputs"]["megapixels"] = megapixels
        workflow["24"]["inputs"]["image"] = garment_name
        workflow["25"]["inputs"]["megapixels"] = megapixels

        if prompt is not None:
            workflow["30"]["inputs"]["text"] = prompt
        if negative_prompt is not None:
            workflow["31"]["inputs"]["text"] = negative_prompt

        if garment_detail_bytes is not None:
            detail_name = self.upload_image_bytes(
                garment_detail_bytes,
                garment_detail_filename or "garment_detail.png",
            )
            workflow["27"] = {"class_type": "LoadImage", "inputs": {"image": detail_name}}
            workflow["28"] = {
                "class_type": "ImageScaleToTotalPixels",
                "inputs": {
                    "image": ["27", 0],
                    "upscale_method": "lanczos",
                    "megapixels": megapixels,
                    "resolution_steps": 16,
                },
            }
            workflow["29"] = {
                "class_type": "VAEEncode",
                "inputs": {"pixels": ["28", 0], "vae": ["12", 0]},
            }
            workflow["36"] = {
                "class_type": "ReferenceLatent",
                "inputs": {"conditioning": ["33", 0], "latent": ["29", 0]},
            }
            workflow["37"] = {
                "class_type": "ReferenceLatent",
                "inputs": {"conditioning": ["35", 0], "latent": ["29", 0]},
            }
            workflow["44"]["inputs"]["positive"] = ["36", 0]
            workflow["44"]["inputs"]["negative"] = ["37", 0]
            if prompt is None:
                workflow["30"]["inputs"]["text"] += " Use image 3 as close-up garment detail reference."

        workflow["40"]["inputs"]["noise_seed"] = resolved_seed
        workflow["42"]["inputs"]["steps"] = actual_steps
        workflow["44"]["inputs"]["cfg"] = actual_cfg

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
                    "variant": pair["variant"],
                    "variant_unet": pair["unet_name"],
                    "text_encoder": pair["clip_name"],
                    "vae": pair["vae_name"],
                    "steps": actual_steps,
                    "cfg": actual_cfg,
                    "seed": resolved_seed,
                    "elapsed_seconds": elapsed,
                    "filename": img_meta["filename"],
                }

        raise RuntimeError(f"No output images produced by ComfyUI for prompt_id={prompt_id}.")
