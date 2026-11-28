#!/usr/bin/env python3
import os
import sys
import argparse
from pathlib import Path

# Try to import huggingface_hub
try:
    from huggingface_hub import hf_hub_download, login, snapshot_download
except ImportError:
    print("Installing huggingface_hub package...")
    import subprocess
    subprocess.run([sys.executable, "-m", "pip", "install", "huggingface_hub"])
    from huggingface_hub import hf_hub_download, login, snapshot_download

# Define Qwen models to download
QWEN_MODELS = [
    {
        "repo_id": "Comfy-Org/Qwen-Image-Edit_ComfyUI",
        "filename": "split_files/diffusion_models/qwen_image_edit_2509_fp8_e4m3fn.safetensors",
        "folder": "diffusion_models",
        "name": "qwen_image_edit_2509_fp8_e4m3fn.safetensors"
    },
    {
        "repo_id": "Comfy-Org/Qwen-Image_ComfyUI",
        "filename": "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors",
        "folder": "text_encoders",
        "name": "qwen_2.5_vl_7b_fp8_scaled.safetensors"
    },
    {
        "repo_id": "Comfy-Org/Qwen-Image_ComfyUI",
        "filename": "split_files/vae/qwen_image_vae.safetensors",
        "folder": "vae",
        "name": "qwen_image_vae.safetensors"
    },
    {
        "repo_id": "lightx2v/Qwen-Image-Lightning",
        "filename": "Qwen-Image-Edit-2509/Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16.safetensors",
        "folder": "loras",
        "name": "Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16.safetensors"
    }
]

def parse_args():
    parser = argparse.ArgumentParser(description="Download try-on models for ComfyUI.")
    parser.add_argument(
        "--choice",
        type=int,
        choices=[1, 2, 3],
        default=None,
        help="Model choice: 1=Qwen-Image-Edit, 2=CatVTON (Stable Diffusion), 3=Both"
    )
    return parser.parse_args()

def main():
    args = parse_args()
    
    print("=== Virtual Try-On Model Downloader ===")
    
    # 1. Handle Hugging Face login
    hf_token = os.environ.get("HF_TOKEN")
    try:
        from kaggle_secrets import UserSecretsClient
        user_secrets = UserSecretsClient()
        hf_token = user_secrets.get_secret("HF_TOKEN")
        print("Successfully retrieved Hugging Face token from Kaggle Secrets.")
    except Exception:
        pass

    if hf_token:
        try:
            login(token=hf_token)
            print("Successfully logged into Hugging Face.")
        except Exception as e:
            print(f"Hugging Face login failed: {e}. Attempting download without login...")
    else:
        print("No HF_TOKEN found. Downloading public models without authentication...")

    # 2. Setup download directory
    if os.path.exists("/kaggle/working"):
        base_dir = Path("/kaggle/working/qwen_models")
    else:
        base_dir = Path("./qwen_models")
        
    # 3. Model selection menu
    choice = args.choice
    if choice is None:
        if sys.stdin.isatty():
            print("\nPlease choose which models to download:")
            print("1. Qwen-Image-Edit 2509 (Default)")
            print("2. CatVTON (Stable Diffusion 1.5-based wrapper)")
            print("3. Both Qwen and CatVTON")
            try:
                choice_str = input("Enter choice (1/2/3) [Default: 3]: ").strip()
                choice = int(choice_str) if choice_str else 3
            except Exception:
                choice = 3
        else:
            # Non-interactive fallback: download both to ensure both work
            print("\nNon-interactive mode detected. Defaulting to choice 3 (Download Both).")
            choice = 3

    print(f"\nSelected Option: Choice {choice}")
    print(f"Target Directory: {base_dir.resolve()}\n")

    # 4. Download Qwen models (Choice 1 or 3)
    if choice in [1, 3]:
        print("--- Downloading Qwen-Image-Edit Models ---")
        for model_info in QWEN_MODELS:
            dest_folder = base_dir / model_info["folder"]
            dest_folder.mkdir(parents=True, exist_ok=True)
            dest_file = dest_folder / model_info["name"]
            
            print(f"Downloading Qwen: {model_info['name']}")
            try:
                if dest_file.exists():
                    print(f"File already exists at {dest_file}, skipping.")
                    continue
                    
                downloaded_path = hf_hub_download(
                    repo_id=model_info["repo_id"],
                    filename=model_info["filename"],
                    local_dir=str(dest_folder),
                    local_dir_use_symlinks=False
                )
                
                repo_file_path = dest_folder / model_info["filename"]
                if repo_file_path.exists() and repo_file_path != dest_file:
                    repo_file_path.rename(dest_file)
                    for parent in list(repo_file_path.parents)[:-3]:
                        try:
                            if parent.exists() and not any(parent.iterdir()):
                                parent.rmdir()
                        except Exception:
                            pass
                print(f"Success! Saved to {dest_file}")
            except Exception as e:
                print(f"Error downloading {model_info['name']}: {e}")

    # 5. Download CatVTON models (Choice 2 or 3)
    if choice in [2, 3]:
        print("\n--- Downloading CatVTON (Stable Diffusion 1.5) Models ---")
        catvton_dir = base_dir / "CatVTON"
        catvton_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            print("Downloading CatVTON repository from risunobushi/catvton_model_lib via snapshot_download...")
            snapshot_download(
                repo_id="risunobushi/catvton_model_lib",
                local_dir=str(catvton_dir),
                local_dir_use_symlinks=False,
                token=hf_token
            )
            print(f"Success! Saved CatVTON models to {catvton_dir}")
        except Exception as e:
            print(f"Error downloading CatVTON models: {e}")

    print("\n=== Download Process Finished ===")
    print(f"To create a Kaggle dataset, go to your Kaggle Notebook outputs, locate the folder '{base_dir.name}', and click 'Create Dataset'.")

if __name__ == "__main__":
    main()
