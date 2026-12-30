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
# Chuyển miền điểm ảnh thành miền tần số
F = np.fft.fft2(img)
# Chuyển dịch vùng tần số thấp về tâm, vùng tần số cao ra ngoài
img_f  = np.fft.fftshift(F)
# Thiết lập khoảng cách Euclid
u, v = np.ogrid[:256, :256]
D = (u-128)**2 + (v-128)**2
D0 = 50
# Xây dựng bộ lọc tần thấp
H = np.exp(-D/(2*(D0**2)))
# Thực hiện lọc tần số thấp
G = img_f * H
# Chuyển ngược về miền không gian
G1= np.fft.ifftshift(G)
back = np.fft.ifft2(G1)
final = np.real(back)
# Hiển thị
plt.figure(figsize = (10,4))

plt.subplot(1,3,1)
plt.imshow(img, cmap = 'gray')
plt.title('1. Original image')

plt.subplot(1,3,2)
plt.imshow(H, cmap = 'gray')
plt.title('2. Gaussian filter matrice')

plt.subplot(1,3,3)
plt.imshow(final, cmap = 'gray')
plt.title('3. Filtered image')

plt.tight_layout()
plt.show()
