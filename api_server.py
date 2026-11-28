"""FastAPI wrapper exposing Virtual Try-On inference over HTTP / Cloudflare Tunnel."""

import asyncio
import base64
import os
from typing import Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse, Response

from comfy_client import ComfyTryOnClient

COMFYUI_URL = os.environ.get("COMFYUI_URL", "http://127.0.0.1:8188")

app = FastAPI(
    title="Virtual Try-On API (Qwen-Image-Edit + ComfyUI)",
    description="Upload a person photo and a garment photo to receive a virtual try-on result image.",
    version="1.0.0",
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


@app.post("/tryon")
async def virtual_tryon(
    person_image: UploadFile = File(..., description="Photo of the person"),
    garment_image: UploadFile = File(..., description="Photo of the target garment"),
    garment_detail_image: Optional[UploadFile] = File(
        None,
        description="Optional cropped garment detail photo (defaults to garment_image)",
    ),
    prompt: Optional[str] = Form(None, description="Optional custom positive prompt"),
    negative_prompt: Optional[str] = Form(None, description="Optional custom negative prompt"),
    steps: int = Form(4, ge=1, le=50, description="Sampling steps (4-8 for Lightning LoRA)"),
    seed: int = Form(-1, description="Random seed (-1 for random)"),
    cfg: float = Form(1.0, ge=0.1, le=20.0, description="Classifier-Free Guidance scale"),
    denoise: float = Form(1.0, ge=0.05, le=1.0, description="Denoise strength"),
    response_format: Literal["image", "base64"] = Form(
        "image",
        description="Return raw PNG image ('image') or JSON with base64 ('base64')",
    ),
) -> Response:
    """Run mask-free virtual try-on and return the generated image."""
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
            prompt=prompt,
            negative_prompt=negative_prompt,
            steps=steps,
            seed=seed,
            cfg=cfg,
            denoise=denoise,
        )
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
            "X-Prompt-Id": str(meta["prompt_id"]),
            "X-Seed": str(meta["seed"]),
            "X-Elapsed-Seconds": str(meta["elapsed_seconds"]),
        },
    )


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("API_PORT", "8000"))
    uvicorn.run("api_server:app", host="0.0.0.0", port=port, log_level="info")
