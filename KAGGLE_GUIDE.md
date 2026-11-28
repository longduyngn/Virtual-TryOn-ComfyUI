# Hướng Dẫn Chạy Virtual Try-On Trên Kaggle (FLUX.2 Klein 4B + FastAPI + Cloudflare)

Tài liệu này hướng dẫn cách chạy quy trình **Virtual Try-On không cần mask** bằng họ mô hình **FLUX.2 [klein] 4B** (~10 GB) trên Kaggle qua GitHub clone, kèm **FastAPI REST API** và **Cloudflare Tunnel**.

---

## 1. File Notebook dùng để đưa lên Kaggle

- Chọn file **`Virtual_TryOn_Kaggle.ipynb`** trong repo `https://github.com/longduyngn/Virtual-TryOn-ComfyUI`.
- Trên Kaggle, chọn **Create → New Notebook → File → Import Notebook → GitHub**, dán link repo `https://github.com/longduyngn/Virtual-TryOn-ComfyUI` và chọn **`Virtual_TryOn_Kaggle.ipynb`** (hoặc tải file `.ipynb` lên trực tiếp).

---

## 2. Quy Trình Chạy Trên Kaggle

### Bước 1: Cấu hình Kaggle Notebook
Ở bảng **Settings** bên phải:
- **Accelerator:** Chọn **GPU T4** (hoặc **T4 x2**).
- **Internet:** Bật **On**.
- **Input (Tùy chọn):** Nếu bạn đã tạo Kaggle Dataset chứa các file `flux-2-klein-4b-fp8.safetensors`, `qwen_3_4b_fp8_mixed.safetensors`, `flux2-vae.safetensors` thì Add Input vào. Nếu **chưa có Dataset**, script sẽ tự tải bản mặc định `klein-4b-fp8` (~10.0 GB, public không cần token).

### Bước 2: Chạy các Cell trong Notebook
1. **Cell 1 (Clone Repo):** Tự động `git clone` repo về `/kaggle/working/Virtual-TryOn-ComfyUI`.
2. **Cell 2 (Tùy chọn tải trước model):** Chỉ bỏ `#` nếu muốn tải trước biến thể khác (`klein-base-4b-fp8`, `klein-4b`, `klein-base-4b`, `klein-9b-fp8`).
3. **Cell 3 (Khởi chạy):** Chạy `python run_comfyui_kaggle.py --variant klein-4b-fp8`. Script sẽ tự động:
   - Clone/cập nhật ComfyUI bản mới nhất (hỗ trợ đầy đủ node FLUX.2).
   - Quét `/kaggle/input` và symlink tất cả model FLUX.2 Klein tìm thấy.
   - Copy workflow sạch **`workflows/Flux2_Klein_TryOn_UI.json`** làm giao diện mặc định.
   - Khởi động **ComfyUI** (port `8188`) + **FastAPI Server** (port `8000`) + **2 Cloudflare Tunnels**.

---

## 3. Gọi API Nhận Ảnh Kết Quả

Khi log in ra:
```text
  ComfyUI Web UI : https://xxxx.trycloudflare.com
  Try-On API URL : https://yyyy.trycloudflare.com
  Swagger Docs   : https://yyyy.trycloudflare.com/docs
  Models Info    : https://yyyy.trycloudflare.com/models
```

### Cách 1: Test trực tiếp trên trình duyệt (Swagger UI)
Mở `https://yyyy.trycloudflare.com/docs` → chọn **`POST /tryon`** → **Try it out** → upload `person_image` và `garment_image` → bấm **Execute**.

### Cách 2: Gọi bằng `curl`
```bash
curl -X POST "https://yyyy.trycloudflare.com/tryon" \
  -F "person_image=@assets/mau.jpg" \
  -F "garment_image=@assets/ao1.jpg" \
  --output result.png
```

### Cách 3: Gọi bằng Python (`client_example.py`)
```bash
python client_example.py --url https://yyyy.trycloudflare.com --person assets/mau.jpg --garment assets/ao1.jpg --output result.png
```
