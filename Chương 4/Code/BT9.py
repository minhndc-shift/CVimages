# Phần code được thực hiện có sự tham khảo quy trình và cách làm của AI.
# Nhiễu muối tiêu xác suất 5% được thay bằng 50% để thấy rõ sự khác biệt của ảnh gốc, ảnh nhiễu và ảnh ở 2 phép lọc
# Ảnh được sử dụng từ nguồn Internet, lưu trong Chương 4/img
import cv2
import matplotlib.pyplot as plt
import numpy as np
import os
dir_path = os.path.dirname(os.path.abspath(__file__))
img_path = os.path.join(dir_path,'..', 'img', 'grayguitar.jpg')
# Đọc ảnh đầu vào dạng ảnh xám
img_original = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
# Định nghĩa hàm thêm nhiễu muối tiêu
def add_noisy(image, prob):
    img_noisy = np.copy(image)
    h,w = image.shape
    # Sinh ma trận ngẫu nhiên để biết điểm ảnh nào thay thế bằng nhiễu
    rdm = np.random.rand(h,w)
    # Vị trí rdm < prob/2 -> Thế bằng nhiễu tiêu
    img_noisy[rdm < prob/2] = 0
    # Vị trí rdm > prob/s -> Thế bằng nhiễu muối
    img_noisy[(rdm >= prob/2) & (rdm < prob)] = 255
    return img_noisy
img_noisy = add_noisy(img_original, 0.5)
# Sử dụng hàm có sẵn để lọc ảnh bằng bộ lọc trung vị có sẵn
img_3 = cv2.medianBlur(img_noisy, 3)
img_5 = cv2.medianBlur(img_noisy, 5)
plt.figure(figsize=(12, 10)) 
plt.subplot(2, 2, 1) 
plt.imshow(img_original, cmap='gray') 
plt.title("1. Ảnh gốc (Original)") 
plt.axis('off') 
plt.subplot(2, 2, 2) 
plt.imshow(img_noisy, cmap='gray') 
plt.title("2. Ảnh Nhiễu Muối Tiêu (p=0.5)") 
plt.axis('off') 
plt.subplot(2, 2, 3) 
plt.imshow(img_3, cmap='gray') 
plt.title("3. Lọc Trung vị 3x3") 
plt.axis('off') 
plt.subplot(2, 2, 4) 
plt.imshow(img_5, cmap='gray') 
plt.title("4. Lọc Trung vị 5x5") 
plt.axis('off') 
plt.tight_layout() 
plt.show()
