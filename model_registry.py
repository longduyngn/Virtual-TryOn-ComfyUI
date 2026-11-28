"""Model registry and compatibility resolver for the FLUX.2 [klein] family."""

from typing import Any, Optional

DEFAULT_VARIANT = "klein-4b-fp8"

DEFAULT_TRYON_PROMPT = (
    "Virtual try-on: Dress the person shown in first image in the exact garment "
    "shown in image 2. Keep the person's face, hair, glasses, body pose, hand "
    "placement, expression, lighting, camera angle, and original background from "
    "first image completely unchanged. Transfer the garment's exact color, pattern, "
    "collar, sleeves, fabric texture, and silhouette from image 2 so it fits "
    "naturally with realistic draping and clean sharp seams."
)

SHARED_VAE = {
    "repo_id": "Comfy-Org/Flux-2-Klein-4B",
    "filename": "split_files/vae/flux2-vae.safetensors",
    "folder": "vae",
    "name": "flux2-vae.safetensors",
    "size_gb": 0.34,
    "gated": False,
}

FLUX2_KLEIN_VARIANTS: dict[str, dict[str, Any]] = {
    "klein-4b-fp8": {
        "description": "FLUX.2 Klein 4B Distilled FP8 (~10.0 GB total, fast 4-step, public)",
        "family_size": "4b",
        "is_base": False,
        "gated": False,
        "default_steps": 4,
        "default_cfg": 1.0,
        "total_size_gb": 10.04,
        "diffusion": {
            "repo_id": "black-forest-labs/FLUX.2-klein-4b-fp8",
            "filename": "flux-2-klein-4b-fp8.safetensors",
            "folder": "diffusion_models",
            "name": "flux-2-klein-4b-fp8.safetensors",
            "size_gb": 4.07,
        },
        "text_encoder": {
            "repo_id": "Comfy-Org/z_image_turbo",
            "filename": "split_files/text_encoders/qwen_3_4b_fp8_mixed.safetensors",
            "folder": "text_encoders",
            "name": "qwen_3_4b_fp8_mixed.safetensors",
            "size_gb": 5.63,
        },
        "vae": SHARED_VAE,
    },
    "klein-4b": {
        "description": "FLUX.2 Klein 4B Distilled BF16 (~16.1 GB total, 4-step, public)",
        "family_size": "4b",
        "is_base": False,
        "gated": False,
        "default_steps": 4,
        "default_cfg": 1.0,
        "total_size_gb": 16.13,
        "diffusion": {
            "repo_id": "Comfy-Org/Flux-2-Klein-4B",
            "filename": "split_files/diffusion_models/flux-2-klein-4b.safetensors",
            "folder": "diffusion_models",
            "name": "flux-2-klein-4b.safetensors",
            "size_gb": 7.75,
        },
        "text_encoder": {
            "repo_id": "Comfy-Org/Flux-2-Klein-4B",
            "filename": "split_files/text_encoders/qwen_3_4b.safetensors",
            "folder": "text_encoders",
            "name": "qwen_3_4b.safetensors",
            "size_gb": 8.04,
        },
        "vae": SHARED_VAE,
    },
    "klein-base-4b-fp8": {
        "description": "FLUX.2 Klein Base 4B FP8 (~10.1 GB total, undistilled 20-step, public)",
        "family_size": "4b",
        "is_base": True,
        "gated": False,
        "default_steps": 20,
        "default_cfg": 5.0,
        "total_size_gb": 10.06,
        "diffusion": {
            "repo_id": "black-forest-labs/FLUX.2-klein-base-4b-fp8",
            "filename": "flux-2-klein-base-4b-fp8.safetensors",
            "folder": "diffusion_models",
            "name": "flux-2-klein-base-4b-fp8.safetensors",
            "size_gb": 4.09,
        },
        "text_encoder": {
            "repo_id": "Comfy-Org/z_image_turbo",
            "filename": "split_files/text_encoders/qwen_3_4b_fp8_mixed.safetensors",
            "folder": "text_encoders",
            "name": "qwen_3_4b_fp8_mixed.safetensors",
            "size_gb": 5.63,
        },
        "vae": SHARED_VAE,
    },
    "klein-base-4b": {
        "description": "FLUX.2 Klein Base 4B BF16 (~16.1 GB total, undistilled 20-step, public)",
        "family_size": "4b",
        "is_base": True,
        "gated": False,
        "default_steps": 20,
        "default_cfg": 5.0,
        "total_size_gb": 16.13,
        "diffusion": {
            "repo_id": "Comfy-Org/Flux-2-Klein-4B",
            "filename": "split_files/diffusion_models/flux-2-klein-base-4b.safetensors",
            "folder": "diffusion_models",
            "name": "flux-2-klein-base-4b.safetensors",
            "size_gb": 7.75,
        },
        "text_encoder": {
            "repo_id": "Comfy-Org/Flux-2-Klein-4B",
            "filename": "split_files/text_encoders/qwen_3_4b.safetensors",
            "folder": "text_encoders",
            "name": "qwen_3_4b.safetensors",
            "size_gb": 8.04,
        },
        "vae": SHARED_VAE,
    },
    "klein-9b-fp8": {
        "description": "FLUX.2 Klein 9B Distilled FP8 (~18.4 GB total, 4-step, gated HF_TOKEN)",
        "family_size": "9b",
        "is_base": False,
        "gated": True,
        "default_steps": 4,
        "default_cfg": 1.0,
        "total_size_gb": 18.43,
        "diffusion": {
            "repo_id": "black-forest-labs/FLUX.2-klein-9b-fp8",
            "filename": "flux-2-klein-9b-fp8.safetensors",
            "folder": "diffusion_models",
            "name": "flux-2-klein-9b-fp8.safetensors",
            "size_gb": 9.43,
        },
        "text_encoder": {
            "repo_id": "Comfy-Org/Flux-2-Klein-9B",
            "filename": "split_files/text_encoders/qwen_3_8b_fp8mixed.safetensors",
            "folder": "text_encoders",
            "name": "qwen_3_8b_fp8mixed.safetensors",
            "size_gb": 8.66,
        },
        "vae": SHARED_VAE,
    },
}

_EXTRA_KNOWN_FILES: list[tuple[str, str]] = [
    ("diffusion_models", "flux-2-klein-9b.safetensors"),
    ("diffusion_models", "flux-2-klein-base-9b-fp8.safetensors"),
    ("diffusion_models", "flux-2-klein-base-9b.safetensors"),
    ("text_encoders", "qwen_3_4b_fp4_flux2.safetensors"),
    ("text_encoders", "qwen_3_4b_fp4_mixed.safetensors"),
    ("text_encoders", "qwen_3_8b.safetensors"),
    ("text_encoders", "qwen_3_8b_fp4mixed.safetensors"),
]


def _build_all_known_files() -> list[tuple[str, str]]:
    seen: set[tuple[str, str]] = set()
    ordered: list[tuple[str, str]] = []
    for cfg in FLUX2_KLEIN_VARIANTS.values():
        for key in ("diffusion", "text_encoder", "vae"):
            pair = (cfg[key]["folder"], cfg[key]["name"])
            if pair not in seen:
                seen.add(pair)
                ordered.append(pair)
    for pair in _EXTRA_KNOWN_FILES:
        if pair not in seen:
            seen.add(pair)
            ordered.append(pair)
    return ordered


ALL_KNOWN_MODEL_FILES: list[tuple[str, str]] = _build_all_known_files()

_VARIANT_PRIORITY = [
    "klein-4b-fp8",
    "klein-4b",
    "klein-base-4b-fp8",
    "klein-base-4b",
    "klein-9b-fp8",
]


def _infer_family_size(unet_name: str) -> str:
    lower = unet_name.lower()
    if "9b" in lower:
        return "9b"
    if "4b" in lower:
        return "4b"
    raise ValueError(f"Cannot infer FLUX.2 Klein size (4b/9b) from UNet name: {unet_name}")


def _compatible_clips(family_size: str, available_clips: list[str]) -> list[str]:
    """Return text encoders matching the UNet hidden dimension (4b->qwen_3_4b, 9b->qwen_3_8b)."""
    token = "qwen_3_4b" if family_size == "4b" else "qwen_3_8b"
    # Prefer fp8_mixed / fp8mixed first, then full bf16, then fp4
    matches = [c for c in available_clips if token in c.lower()]
    return sorted(matches, key=lambda name: ("fp8" not in name.lower(), "fp4" in name.lower(), name))


def _resolve_vae(available_vaes: list[str]) -> str:
    if SHARED_VAE["name"] in available_vaes:
        return SHARED_VAE["name"]
    for v in available_vaes:
        if "flux2" in v.lower() or "ae" in v.lower():
            return v
    raise ValueError(
        f"Missing FLUX.2 VAE ({SHARED_VAE['name']}). Available VAEs: {available_vaes}"
    )


def _sampling_defaults(unet_name: str) -> tuple[int, float]:
    is_base = "base" in unet_name.lower()
    return (20, 5.0) if is_base else (4, 1.0)


def resolve_pair(
    available_unets: list[str],
    available_clips: list[str],
    available_vaes: list[str],
    requested_variant: Optional[str] = None,
) -> dict[str, Any]:
    """Resolve a compatible (unet, text_encoder, vae) tuple and sampling defaults.

    Never pairs a 4B UNet with an 8B encoder or a 9B UNet with a 4B encoder.
    """
    vae_name = _resolve_vae(available_vaes)

    if requested_variant:
        if requested_variant in FLUX2_KLEIN_VARIANTS:
            spec = FLUX2_KLEIN_VARIANTS[requested_variant]
            unet_name = spec["diffusion"]["name"]
            if unet_name not in available_unets:
                raise ValueError(
                    f"Requested variant '{requested_variant}' requires UNet '{unet_name}', "
                    f"which is not installed. Available UNets: {available_unets}"
                )
            family_size = spec["family_size"]
            preferred_clip = spec["text_encoder"]["name"]
            compat_clips = _compatible_clips(family_size, available_clips)
            if not compat_clips:
                req_tok = "qwen_3_4b*" if family_size == "4b" else "qwen_3_8b*"
                raise ValueError(
                    f"Requested variant '{requested_variant}' requires a compatible {req_tok} "
                    f"text encoder. Available text encoders: {available_clips}"
                )
            clip_name = preferred_clip if preferred_clip in compat_clips else compat_clips[0]
            return {
                "variant": requested_variant,
                "unet_name": unet_name,
                "clip_name": clip_name,
                "vae_name": vae_name,
                "default_steps": spec["default_steps"],
                "default_cfg": spec["default_cfg"],
                "family_size": family_size,
                "is_base": spec["is_base"],
            }

        if requested_variant in available_unets:
            unet_name = requested_variant
            family_size = _infer_family_size(unet_name)
            compat_clips = _compatible_clips(family_size, available_clips)
            if not compat_clips:
                req_tok = "qwen_3_4b*" if family_size == "4b" else "qwen_3_8b*"
                raise ValueError(
                    f"UNet '{unet_name}' requires a compatible {req_tok} text encoder. "
                    f"Available text encoders: {available_clips}"
                )
            steps, cfg = _sampling_defaults(unet_name)
            return {
                "variant": unet_name,
                "unet_name": unet_name,
                "clip_name": compat_clips[0],
                "vae_name": vae_name,
                "default_steps": steps,
                "default_cfg": cfg,
                "family_size": family_size,
                "is_base": "base" in unet_name.lower(),
            }

        raise ValueError(
            f"Unknown or uninstalled variant '{requested_variant}'. "
            f"Supported presets: {list(FLUX2_KLEIN_VARIANTS.keys())}; "
            f"installed UNets: {available_unets}"
        )

    # Auto-detect best complete pair
    for key in _VARIANT_PRIORITY:
        spec = FLUX2_KLEIN_VARIANTS[key]
        unet_name = spec["diffusion"]["name"]
        if unet_name in available_unets:
            compat_clips = _compatible_clips(spec["family_size"], available_clips)
            if compat_clips:
                clip_name = (
                    spec["text_encoder"]["name"]
                    if spec["text_encoder"]["name"] in compat_clips
                    else compat_clips[0]
                )
                return {
                    "variant": key,
                    "unet_name": unet_name,
                    "clip_name": clip_name,
                    "vae_name": vae_name,
                    "default_steps": spec["default_steps"],
                    "default_cfg": spec["default_cfg"],
                    "family_size": spec["family_size"],
                    "is_base": spec["is_base"],
                }

    # Fallback: any klein UNet with a compatible Qwen3 encoder
    for unet_name in available_unets:
        if "klein" not in unet_name.lower():
            continue
        try:
            family_size = _infer_family_size(unet_name)
        except ValueError:
            continue
        compat_clips = _compatible_clips(family_size, available_clips)
        if compat_clips:
            steps, cfg = _sampling_defaults(unet_name)
            return {
                "variant": unet_name,
                "unet_name": unet_name,
                "clip_name": compat_clips[0],
                "vae_name": vae_name,
                "default_steps": steps,
                "default_cfg": cfg,
                "family_size": family_size,
                "is_base": "base" in unet_name.lower(),
            }

    raise ValueError(
        "No compatible FLUX.2 Klein (UNet + Qwen3 text encoder) pair found. "
        f"Available UNets: {available_unets}; Available CLIPs: {available_clips}"
    )
