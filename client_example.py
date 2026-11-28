"""Example CLI client for calling the FLUX.2 Klein Virtual Try-On API via Cloudflare Tunnel."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import requests


def main() -> None:
    parser = argparse.ArgumentParser(description="Call the FLUX.2 Klein Virtual Try-On FastAPI endpoint.")
    parser.add_argument("--url", required=True, help="Base API URL (e.g. https://xxxx.trycloudflare.com)")
    parser.add_argument("--person", default="assets/mau.jpg", help="Path to person image")
    parser.add_argument("--garment", default="assets/ao1.jpg", help="Path to garment image")
    parser.add_argument("--detail", default=None, help="Optional path to garment detail image")
    parser.add_argument("--variant", default=None, help="Optional FLUX.2 Klein variant (e.g. klein-4b-fp8)")
    parser.add_argument("--steps", type=int, default=None, help="Sampling steps (auto: 4 Distilled / 20 Base)")
    parser.add_argument("--cfg", type=float, default=None, help="CFG scale (auto: 1.0 Distilled / 5.0 Base)")
    parser.add_argument("--seed", type=int, default=-1, help="Seed (-1 for random)")
    parser.add_argument("--megapixels", type=float, default=1.0, help="Target megapixels (0.25 - 2.0)")
    parser.add_argument("--output", default="tryon_result.png", help="Output PNG path")
    args = parser.parse_args()

    api_url = args.url.rstrip("/")
    health = requests.get(f"{api_url}/health", timeout=15)
    health.raise_for_status()
    print("Server health:", health.json())

    data: dict[str, str] = {
        "seed": str(args.seed),
        "megapixels": str(args.megapixels),
        "response_format": "image",
    }
    if args.variant:
        data["variant"] = args.variant
    if args.steps is not None:
        data["steps"] = str(args.steps)
    if args.cfg is not None:
        data["cfg"] = str(args.cfg)

    with ExitStack() as stack:
        person_fh = stack.enter_context(open(args.person, "rb"))
        garment_fh = stack.enter_context(open(args.garment, "rb"))
        files = {
            "person_image": (Path(args.person).name, person_fh, "image/jpeg"),
            "garment_image": (Path(args.garment).name, garment_fh, "image/jpeg"),
        }
        if args.detail:
            detail_fh = stack.enter_context(open(args.detail, "rb"))
            files["garment_detail_image"] = (Path(args.detail).name, detail_fh, "image/jpeg")

        print(f"Sending Virtual Try-On request to {api_url}/tryon ...")
        resp = requests.post(f"{api_url}/tryon", files=files, data=data, timeout=300)
        resp.raise_for_status()

    out_path = Path(args.output)
    out_path.write_bytes(resp.content)
    print(
        f"Saved result to {out_path.resolve()} "
        f"(UNet={resp.headers.get('X-Model-Unet')}, "
        f"Steps={resp.headers.get('X-Steps')}, "
        f"Elapsed={resp.headers.get('X-Elapsed-Seconds')}s)"
    )


if __name__ == "__main__":
    main()
