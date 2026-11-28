# Hướng Dẫn Chạy Virtual Try-On Trên Kaggle (GitHub Clone + FastAPI + Cloudflare)

Tài liệu này hướng dẫn cách chạy quy trình **Virtual Try-On** bằng cách clone trực tiếp repository từ GitHub trên Kaggle, khởi chạy **ComfyUI** cùng **FastAPI REST API** và mở **Cloudflare Tunnel** để gọi API nhận ảnh đầu ra.

---

## 1. Quy Trình Chạy Trên Kaggle

### Bước 1: Cấu hình Kaggle Notebook
1. Mở/Import tệp `Virtual_TryOn_Kaggle.ipynb` lên Kaggle.
2. Ở bảng **Settings** bên phải:
   - **Accelerator:** Chọn **GPU T4** (hoặc **T4 x2**).
   - **Internet:** Bật **On**.
3. Ở mục **Input** -> **Add Input**, thêm Dataset chứa model Qwen-Image-Edit của bạn (ví dụ `duylongngn/qwen-model`).

### Bước 2: Chạy các Cell trong Notebook
1. **Cell 1:** Tự động `git clone` repo từ GitHub vào `/kaggle/working/Virtual-TryOn-ComfyUI`.
2. **Cell 2 (Tùy chọn):** Chỉ bỏ comment nếu bạn chưa gắn Kaggle Dataset và muốn tải model trực tiếp từ HuggingFace.
3. **Cell 3:** Chạy `python run_comfyui_kaggle.py`. Script sẽ tự động:
   - Cài đặt ComfyUI, `ComfyUI-EditUtils` và các thư viện FastAPI.
   - Quét `/kaggle/input` và tạo symlink các file model.
   - Khởi động **ComfyUI** (port `8188`) và **FastAPI Server** (port `8000`).
   - Mở **2 đường truyền Cloudflare Tunnel**:
     - Link **ComfyUI Web UI** (để chỉnh sửa/xem node trên trình duyệt).
     - Link **Try-On API URL** (để gọi `POST /tryon` hoặc mở `/docs`).

---

## 2. Gọi API Nhận Ảnh Kết Quả

Sau khi thấy log in ra:
```text
  ComfyUI Web UI : https://xxxx.trycloudflare.com
  Try-On API URL : https://yyyy.trycloudflare.com
  Swagger Docs   : https://yyyy.trycloudflare.com/docs
```

### Cách 1: Test trực tiếp trên trình duyệt (Swagger UI)
Truy cập `https://yyyy.trycloudflare.com/docs` -> chọn `POST /tryon` -> **Try it out** -> upload `person_image` và `garment_image` -> bấm **Execute** để xem và tải ảnh kết quả.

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
