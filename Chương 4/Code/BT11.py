# Cho ảnh kích thước 256 x 256, tạo bộ lọc tần thấp trên miền điểm ảnh sao cho hiệu năng tương tự bài 8 -> sigma = 3
# Phần code có sự tham khảo về các bước thực hiện và cách sử dụng các công cụ liên quan từ AI
# Ảnh trong bài tập là ảnh từ nguồn Internet, đen trắng và được lưu trong thư mục Chương 4/img
import cv2
import matplotlib.pyplot as plt
import numpy as np
import os
dir_path = os.path.dirname(os.path.abspath(__file__))
img_path = os.path.join(dir_path,'..', 'img', 'grayguitar.jpg')
img_original = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
# Chuyển ảnh từ kích thước gốc thành kích thước 256 x 256
img = cv2.resize(img_original, (256, 256))
sigma = 3
ksize = 19 #Kích thước Kernel lọc xấp xỉ 2*3*sigma + 1 để đảm bảo lấy được 99.7% phổ
# Tạo ma trận số x, y theo cặp
x, y = np.ogrid[-9:10, -9:10]
# Tạo gaussian_kernel
gaussian_kernel = (1/ (2*np.pi * (sigma**2))) * np.exp(-(x**2 + y**2)/(2*(sigma**2)))
# Chuẩn hoá gaussian_kernel
gaussian_kernel  = gaussian_kernel / np.sum(gaussian_kernel)
# Trượt bộ lọc gaussian trên ảnh gốc
final = cv2.filter2D(img, -1, gaussian_kernel)
# Hiển thị kết quả trực quan
plt.figure(figsize = (12,5))

plt.subplot(1,3,1)
plt.imshow(img, cmap = 'gray')
plt.title('1. Original Image')
plt.axis('off')

plt.subplot(1,3,2)
plt.imshow(gaussian_kernel, cmap = 'viridis')
plt.title('2. Gaussian Kernel with sigma = 3 and size = 19x19')
plt.axis('off')

plt.subplot(1,3,3)
plt.imshow(final, cmap = 'gray')
plt.title('3. Final image')
plt.axis('off')

plt.tight_layout()
plt.show()
