"""FastAPI wrapper exposing FLUX.2 [klein] Virtual Try-On inference over HTTP / Cloudflare Tunnel."""

import asyncio
import base64
import os
from typing import Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse, Response

from comfy_client import ComfyTryOnClient
from model_registry import FLUX2_KLEIN_VARIANTS

COMFYUI_URL = os.environ.get("COMFYUI_URL", "http://127.0.0.1:8188")

app = FastAPI(
    title="Virtual Try-On API (FLUX.2 Klein + ComfyUI)",
    description=(
        "Upload a person photo and a garment photo to receive a mask-free virtual try-on image "
        "powered by FLUX.2 [klein] 4B & family."
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = ComfyTryOnClient(base_url=COMFYUI_URL)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """Redirect root URL to interactive Swagger documentation."""
    return RedirectResponse(url="/docs")


@app.get("/health")
def health() -> dict[str, object]:
    """Check API and underlying ComfyUI server readiness."""
    ready = client.is_ready()
    return {
        "status": "ok" if ready else "comfyui_unavailable",
        "comfyui_url": COMFYUI_URL,
        "comfyui_ready": ready,
    }


@app.get("/models")
def list_models() -> dict[str, object]:
    """List installed FLUX.2 Klein models in ComfyUI and supported variant presets."""
    if not client.is_ready():
        raise HTTPException(
            status_code=503,
            detail="ComfyUI backend is not ready yet. Please retry in a few seconds.",
        )
    installed = client.get_installed_models()
    return {
        "installed": installed,
        "supported_variants": {
            k: {
                "description": v["description"],
                "unet": v["diffusion"]["name"],
                "text_encoder": v["text_encoder"]["name"],
                "vae": v["vae"]["name"],
                "default_steps": v["default_steps"],
                "default_cfg": v["default_cfg"],
                "total_size_gb": v["total_size_gb"],
                "gated": v["gated"],
            }
            for k, v in FLUX2_KLEIN_VARIANTS.items()
        },
    }


@app.post("/tryon")
async def virtual_tryon(
    person_image: UploadFile = File(..., description="Photo of the person"),
    garment_image: UploadFile = File(..., description="Photo of the target garment"),
    garment_detail_image: Optional[UploadFile] = File(
        None,
        description="Optional cropped garment detail photo",
    ),
    variant: Optional[str] = Form(
        None,
        description="Optional FLUX.2 Klein variant (e.g. klein-4b-fp8, klein-4b, klein-base-4b-fp8, klein-9b-fp8) or auto-detect",
    ),
    prompt: Optional[str] = Form(None, description="Optional custom positive prompt"),
    negative_prompt: Optional[str] = Form(None, description="Optional custom negative prompt"),
    steps: Optional[int] = Form(
        None,
        ge=1,
        le=50,
        description="Sampling steps (auto: 4 for Distilled, 20 for Base)",
    ),
    seed: int = Form(-1, description="Random seed (-1 for random)"),
    cfg: Optional[float] = Form(
        None,
        ge=0.1,
        le=20.0,
        description="CFG scale (auto: 1.0 for Distilled, 5.0 for Base)",
    ),
    megapixels: float = Form(
        1.0,
        ge=0.25,
        le=2.0,
        description="Target resolution in megapixels (preserves person aspect ratio)",
    ),
    response_format: Literal["image", "base64"] = Form(
        "image",
        description="Return raw PNG image ('image') or JSON with base64 ('base64')",
    ),
) -> Response:
    """Run mask-free FLUX.2 Klein virtual try-on and return the generated image."""
    if not client.is_ready():
        raise HTTPException(
            status_code=503,
            detail="ComfyUI backend is not ready yet. Please retry in a few seconds.",
        )

    person_bytes = await person_image.read()
    garment_bytes = await garment_image.read()
    detail_bytes = await garment_detail_image.read() if garment_detail_image else None

    if not person_bytes or not garment_bytes:
        raise HTTPException(status_code=400, detail="person_image and garment_image cannot be empty.")

    try:
        img_bytes, meta = await asyncio.to_thread(
            client.run_tryon,
            person_bytes=person_bytes,
            person_filename=person_image.filename or "person.png",
            garment_bytes=garment_bytes,
            garment_filename=garment_image.filename or "garment.png",
            garment_detail_bytes=detail_bytes,
            garment_detail_filename=garment_detail_image.filename if garment_detail_image else None,
            variant=variant.strip() if variant else None,
            prompt=prompt,
            negative_prompt=negative_prompt,
            steps=steps,
            seed=seed,
            cfg=cfg,
            megapixels=megapixels,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except TimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    if response_format == "base64":
        return JSONResponse(
            content={
                "image_base64": base64.b64encode(img_bytes).decode("utf-8"),
                "mime_type": "image/png",
                **meta,
            }
        )

    return Response(
        content=img_bytes,
        media_type="image/png",
        headers={
            "X-Model-Unet": str(meta["variant_unet"]),
            "X-Prompt-Id": str(meta["prompt_id"]),
            "X-Seed": str(meta["seed"]),
            "X-Steps": str(meta["steps"]),
            "X-Elapsed-Seconds": str(meta["elapsed_seconds"]),
        },
    )


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("API_PORT", "8000"))
    uvicorn.run("api_server:app", host="0.0.0.0", port=port, log_level="info")
