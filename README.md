# Virtual Try-On (FLUX.2 [klein] 4B & Family + ComfyUI + FastAPI)

Mask-free multi-reference Virtual Try-On pipeline powered exclusively by **FLUX.2 [klein] 4B & Family** inside **ComfyUI**, wrapped with a **FastAPI** REST endpoint and exposed via **Cloudflare Tunnel** for one-click Kaggle deployment.

---

## Repository Structure

```text
├── model_registry.py                       # FLUX.2 Klein family specs & safe UNet/Qwen3 pair resolver
├── api_server.py                           # FastAPI server (POST /tryon, GET /models, GET /health, /docs)
├── comfy_client.py                         # ComfyUI HTTP API client (auto-detects installed Klein variant)
├── client_example.py                       # CLI example to call the tunneled API
├── run_comfyui_kaggle.py                   # All-in-one Kaggle launcher (ComfyUI + FastAPI + Cloudflared)
├── download_models.py                      # HuggingFace downloader for FLUX.2 Klein variants
├── Virtual_TryOn_Kaggle.ipynb              # Clean Kaggle notebook (clones repo & runs)
├── requirements.txt                        # Python dependencies for API & client
├── workflows/
│   ├── Flux2_Klein_TryOn_UI.json           # Clean, flat 24-node ComfyUI Web UI workflow (no subgraphs)
│   └── flux2_klein_tryon_api.json          # Matching API-format workflow for programmatic execution
└── assets/
    ├── mau.jpg                             # Sample person image
    ├── ao1.jpg                             # Sample garment 1
    └── ao2.jpg                             # Sample garment 2
```

---

## Supported FLUX.2 [klein] Family Variants

All 4B variants are **public (no HF Token required)** and total **~10 GB** in FP8:

| Variant (`--variant`) | UNet (`diffusion_models/`) | Text Encoder (`text_encoders/`) | VAE (`vae/`) | Total Size | Default Steps / CFG |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`klein-4b-fp8`** *(Default)* | `flux-2-klein-4b-fp8.safetensors` | `qwen_3_4b_fp8_mixed.safetensors` | `flux2-vae.safetensors` | **~10.0 GB** | `4` steps / CFG `1.0` |
| **`klein-base-4b-fp8`** | `flux-2-klein-base-4b-fp8.safetensors` | `qwen_3_4b_fp8_mixed.safetensors` | `flux2-vae.safetensors` | **~10.1 GB** | `20` steps / CFG `5.0` |
| **`klein-4b`** | `flux-2-klein-4b.safetensors` | `qwen_3_4b.safetensors` | `flux2-vae.safetensors` | **~16.1 GB** | `4` steps / CFG `1.0` |
| **`klein-base-4b`** | `flux-2-klein-base-4b.safetensors` | `qwen_3_4b.safetensors` | `flux2-vae.safetensors` | **~16.1 GB** | `20` steps / CFG `5.0` |
| **`klein-9b-fp8`** *(Gated)* | `flux-2-klein-9b-fp8.safetensors` | `qwen_3_8b_fp8mixed.safetensors` | `flux2-vae.safetensors` | **~18.4 GB** | `4` steps / CFG `1.0` |

> **Important:** `4b` UNets always pair with `qwen_3_4b*` text encoders, and `9b` UNets always pair with `qwen_3_8b*`. `model_registry.resolve_pair()` enforces this automatically so mismatched tensor shapes never happen.

---

## Clean ComfyUI Workflow Architecture (4 Stages, Zero Subgraphs)

Both `workflows/Flux2_Klein_TryOn_UI.json` and `workflows/flux2_klein_tryon_api.json` use the exact same 24 flat native `comfy-core` nodes:

1. **Models:** `UNETLoader` (`flux-2-klein-4b-fp8`) + `CLIPLoader` (`qwen_3_4b_fp8_mixed`, `type="flux2"`) + `VAELoader` (`flux2-vae`).
2. **Input Scaling & Encoding:** `LoadImage` (Person & Garment) → `ImageScaleToTotalPixels` (`1.0 MP`, `resolution_steps=16`, `lanczos`) → `GetImageSize` (locks output canvas to Person's aspect ratio) + `VAEEncode`.
3. **Multi-Reference Conditioning:** `CLIPTextEncode` → chained `ReferenceLatent` (Ref 1 = Person, Ref 2 = Garment) on both Positive & Negative streams.
4. **Flux.2 Sampling & Output:** `Flux2Scheduler` + `EmptyFlux2LatentImage` + `CFGGuider` + `SamplerCustomAdvanced` (`euler`) → `VAEDecode` → `SaveImage`.

---

## Quickstart on Kaggle

1. Import **`Virtual_TryOn_Kaggle.ipynb`** into Kaggle (**File → Import Notebook → GitHub → `https://github.com/longduyngn/Virtual-TryOn-ComfyUI`**).
2. In Kaggle Notebook **Settings**:
   - **Accelerator:** GPU T4 (or T4 x2)
   - **Internet:** **On**
   - **Add Input (Optional):** Attach a Kaggle dataset containing FLUX.2 Klein weights. If omitted, `run_comfyui_kaggle.py` automatically downloads `klein-4b-fp8` (~10.0 GB).
3. Run the cells in `Virtual_TryOn_Kaggle.ipynb`.
4. Copy the printed **Cloudflare Tunnel** URLs:
   - **ComfyUI Web UI:** `https://xxxx.trycloudflare.com`
   - **Try-On API & Swagger Docs:** `https://yyyy.trycloudflare.com/docs`

---

## Calling the Virtual Try-On API

### Option 1: Swagger UI (Browser)
Open `https://yyyy.trycloudflare.com/docs`, expand **`POST /tryon`**, upload `person_image` and `garment_image`, and click **Execute**.

### Option 2: `curl`
```bash
curl -X POST "https://yyyy.trycloudflare.com/tryon" \
  -F "person_image=@assets/mau.jpg" \
  -F "garment_image=@assets/ao1.jpg" \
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

See [KAGGLE_GUIDE.md](KAGGLE_GUIDE.md) for detailed Vietnamese instructions.
