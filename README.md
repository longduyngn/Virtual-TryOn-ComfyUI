# Virtual Try-On (Qwen-Image-Edit 2509 + ComfyUI + FastAPI)

Mask-free Virtual Try-On pipeline powered by **Qwen-Image-Edit 2509 (FP8)** + **Lightning 4-step LoRA** in **ComfyUI**, wrapped with a **FastAPI** REST endpoint and exposed via **Cloudflare Tunnel** for one-click Kaggle deployment.

---

## Repository Structure

```text
├── api_server.py                  # FastAPI server (POST /tryon, GET /health, Swagger /docs)
├── comfy_client.py                # ComfyUI HTTP API client
├── client_example.py              # CLI example to call the tunneled API
├── run_comfyui_kaggle.py          # All-in-one Kaggle launcher (ComfyUI + FastAPI + Cloudflared)
├── download_models.py             # Optional HuggingFace model downloader
├── Virtual_TryOn_Kaggle.ipynb     # Clean Kaggle notebook (clones repo & runs)
├── requirements.txt               # Python dependencies for API & client
├── workflows/
│   ├── Virtual_TryOn.json         # ComfyUI Web UI workflow
│   └── tryon_api_workflow.json    # Flattened API-format workflow for programmatic execution
└── assets/
    ├── mau.jpg                    # Sample person image
    ├── ao1.jpg                    # Sample garment 1
    └── ao2.jpg                    # Sample garment 2
```

---

## Quickstart on Kaggle

1. Import `Virtual_TryOn_Kaggle.ipynb` into Kaggle (or create a new notebook and clone this repo).
2. In Kaggle Notebook **Settings**:
   - **Accelerator:** GPU T4 (or T4 x2)
   - **Internet:** **On**
   - **Add Input:** Attach your Kaggle model dataset (e.g., `duylongngn/qwen-model`).
3. Run the cells in `Virtual_TryOn_Kaggle.ipynb`.
4. Copy the printed **Cloudflare Tunnel** URLs:
   - **ComfyUI Web UI:** `https://xxxx.trycloudflare.com`
   - **Try-On API & Swagger Docs:** `https://yyyy.trycloudflare.com/docs`

---

## Calling the Virtual Try-On API

### Option 1: Swagger UI (Browser)
Open `https://yyyy.trycloudflare.com/docs`, expand **`POST /tryon`**, upload `person_image` and `garment_image`, and click **Execute** to preview/download the generated image.

### Option 2: `curl`
```bash
curl -X POST "https://yyyy.trycloudflare.com/tryon" \
  -F "person_image=@assets/mau.jpg" \
  -F "garment_image=@assets/ao1.jpg" \
  -F "steps=4" \
  -F "denoise=1.0" \
  --output result.png
```

### Option 3: Python Client
```bash
python client_example.py \
  --url https://yyyy.trycloudflare.com \
  --person assets/mau.jpg \
  --garment assets/ao1.jpg \
  --output result.png
```

### Option 4: JSON Base64 Response
Pass `-F "response_format=base64"` to receive:
```json
{
  "image_base64": "...",
  "mime_type": "image/png",
  "prompt_id": "...",
  "seed": 123456789,
  "steps": 4,
  "elapsed_seconds": 18.42,
  "filename": "qwen_vton_00001_.png"
}
```

---

## Model Footprint & Lighter Alternatives

The current **Qwen-Image-Edit 2509 FP8** stack totals **~30.9 GB** on disk (`~20.4 GB` UNet + `~9.4 GB` Qwen2.5-VL-7B + `~0.85 GB` Lightning LoRA + `~0.25 GB` VAE). If you want a smaller, faster model for Kaggle/T4 or consumer GPUs:

| Model | Approx. Disk Size | VRAM Needed | Mask-Free? | Pros / Cons |
| :--- | :--- | :--- | :--- | :--- |
| **CatVTON** (`zhengchong/CatVTON`) | **~2–4 GB** | **< 8 GB** | No (needs garment mask) | Ultra-lightweight & fast; pair with auto-segmentation (SCHP / Segformer / SAM2) to avoid manual masking |
| **OOTDiffusion** | **~5–6 GB** | **~8–12 GB** | Needs auto-mask | SD 1.5-based, good garment fidelity for upper/lower/full-body |
| **IDM-VTON** | **~7–10 GB** | **~12–16 GB** | Needs auto-mask | Strong detail preservation (logos/textures), SDXL-based |
| **Qwen-Image-Edit-2509 GGUF (`Q4_K_M`)** | **~13.1 GB** (UNet) | **~12–16 GB** | **Yes** | Cuts UNet size from 20.4 GB to 13.1 GB while keeping mask-free multi-image editing |

See [KAGGLE_GUIDE.md](KAGGLE_GUIDE.md) for detailed Vietnamese setup instructions.
