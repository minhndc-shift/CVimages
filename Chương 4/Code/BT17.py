# Mã nguồn của miniproject sinh bởi AI
# Ảnh được sử dụng trong bài lấy từ nguồn Internet, đã qua cắt sửa cơ bản để loại bỏ viền thừa
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# --- Đọc ảnh và chuẩn hoá về 256x256 ---
dir_path = os.path.dirname(os.path.abspath(__file__))
img_path = os.path.join(dir_path, '..', 'img', 'thieusang.jpg')  # đổi sang ảnh ban đêm khi test
img_original = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
img = cv2.resize(img_original, (256, 256))

# --- Bước a: Khử nhiễu nhẹ, bảo toàn biên (Bilateral Filter) ---
step_a = cv2.bilateralFilter(img, d=5, sigmaColor=25, sigmaSpace=25)

# --- Bước b: Tăng sáng (Gamma) & tăng tương phản cục bộ (CLAHE) ---
bright = np.clip((step_a / 255.0) ** 0.65 * 255, 0, 255).astype(np.uint8)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
step_b = clahe.apply(bright)

# --- Bước c: Làm nổi bật biên có ngưỡng trong miền Fourier ---
# 1. Biến đổi Fourier 2D và dời tâm
F = np.fft.fft2(step_b)
F_shift = np.fft.fftshift(F)

# 2. Tạo bộ lọc thông cao Gaussian H_hp = 1 - H_lp
rows, cols = step_b.shape
u, v = np.ogrid[:rows, :cols]
D2 = (u - rows // 2)**2 + (v - cols // 2)**2
D0 = 20
H_hp = 1 - np.exp(-D2 / (2 * D0**2))

# 3. Nhân bộ lọc và đưa ngược về miền ảnh
high_freq = np.fft.ifft2(np.fft.ifftshift(F_shift * H_hp)).real

# 4. Chặn nhiễu nhỏ bằng ngưỡng T rồi cộng ngược biên vào ảnh bước b
T = 10
k = 1.2
high_freq = np.where(np.abs(high_freq) >= T, high_freq, 0)
final = np.clip(step_b + k * high_freq, 0, 255).astype(np.uint8)

# --- Hiển thị kết quả ---
plt.figure(figsize=(14, 4))

plt.subplot(1, 4, 1)
plt.imshow(img, cmap='gray', vmin=0, vmax=255)
plt.title('1. Ảnh gốc')
plt.axis('off')

plt.subplot(1, 4, 2)
plt.imshow(step_a, cmap='gray', vmin=0, vmax=255)
plt.title('2. Bước a: Khử nhiễu')
plt.axis('off')

plt.subplot(1, 4, 3)
plt.imshow(step_b, cmap='gray', vmin=0, vmax=255)
plt.title('3. Bước b: Tương phản')
plt.axis('off')

plt.subplot(1, 4, 4)
plt.imshow(final, cmap='gray', vmin=0, vmax=255)
plt.title('4. Bước c: Nổi bật biên')
plt.axis('off')

plt.tight_layout()
plt.show()