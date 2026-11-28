"""Example client for calling the Virtual Try-On API via Cloudflare Tunnel."""

import argparse
from pathlib import Path

import requests


def main() -> None:
    parser = argparse.ArgumentParser(description="Call the Virtual Try-On FastAPI endpoint.")
    parser.add_argument("--url", required=True, help="Base API URL (e.g. https://xxxx.trycloudflare.com)")
    parser.add_argument("--person", default="assets/mau.jpg", help="Path to person image")
    parser.add_argument("--garment", default="assets/ao1.jpg", help="Path to garment image")
    parser.add_argument("--detail", default=None, help="Optional path to garment detail image")
    parser.add_argument("--steps", type=int, default=4, help="Sampling steps")
    parser.add_argument("--seed", type=int, default=-1, help="Seed (-1 for random)")
    parser.add_argument("--denoise", type=float, default=1.0, help="Denoise strength")
    parser.add_argument("--output", default="tryon_result.png", help="Output PNG path")
    args = parser.parse_args()

    api_url = args.url.rstrip("/")
    health = requests.get(f"{api_url}/health", timeout=15)
    health.raise_for_status()
    print("Server health:", health.json())

    files = {
        "person_image": (Path(args.person).name, open(args.person, "rb"), "image/jpeg"),
        "garment_image": (Path(args.garment).name, open(args.garment, "rb"), "image/jpeg"),
    }
    if args.detail:
        files["garment_detail_image"] = (Path(args.detail).name, open(args.detail, "rb"), "image/jpeg")

    data = {
        "steps": str(args.steps),
        "seed": str(args.seed),
        "denoise": str(args.denoise),
        "response_format": "image",
    }

    print(f"Sending Virtual Try-On request to {api_url}/tryon ...")
    resp = requests.post(f"{api_url}/tryon", files=files, data=data, timeout=300)
    resp.raise_for_status()

    out_path = Path(args.output)
    out_path.write_bytes(resp.content)
    print(f"Saved result to {out_path.resolve()} (Elapsed: {resp.headers.get('X-Elapsed-Seconds')}s)")


if __name__ == "__main__":
    main()
