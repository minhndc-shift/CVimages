# Phần code có sự tham khảo về các bước thực hiện và cách sử dụng các công cụ liên quan từ AI
# Ảnh trong bài tập là ảnh từ nguồn Internet, đen trắng và được lưu trong thư mục Chương 4/img
import cv2
import matplotlib.pyplot as plt
import numpy as np
import os
dir_path = os.path.dirname(os.path.abspath(__file__))
img_path = os.path.join(dir_path,'..', 'img', 'grayguitar.jpg')
img_original = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
# Ie = I + (I - Ig)
# Có 2 cách tạo Ig -> tạo Gaussian Kernel thủ công hoặc sử dụng có sẵn
# Ở đây với 2 tham số sigma 10, 20. Ta sẽ làm thủ công 10, sử dụng thư viện sẵn có với sigma = 20
sigma1 = 10
sigma2 = 20
# Tạo thủ công gaussian_kernel sigma=10
ksize1 = 61
k = 30
x, y = np.ogrid[-30:31, -30:31]
gaussian_kernel1 = (1 / (2 * np.pi * (sigma1**2))) * np.exp(-(x**2 + y**2)/(2 * (sigma1**2)))
gaussian_kernel1 = gaussian_kernel1 / np.sum(gaussian_kernel1)
Ig1 = cv2.filter2D(img_original, -1, gaussian_kernel1)
Ig1_f = Ig1.astype(np.float32)
I_f = img_original.astype(np.float32)
mask1 = I_f - Ig1_f
Ie1_f = I_f + mask1
final1 = np.clip(Ie1_f,0,255).astype(np.uint8)
# Sử dụng thư viện có sẵn với sigma = 20
wus = cv2.getGaussianKernel(121, 20)
gaussian_kernel2 = wus @ wus.T
Ig2_f = cv2.GaussianBlur(I_f,(0,0), sigmaX = sigma2)
mask2 = I_f - Ig2_f
Ie2_f = I_f + mask2
final2 = np.clip(Ie2_f, 0, 255).astype(np.uint8)

plt.figure(figsize = (16,9))

plt.subplot(2,3,1)
plt.imshow(img_original, cmap = 'gray')
plt.title('1. Original image')
plt.axis('off')

plt.subplot(2,3,2)
plt.imshow(gaussian_kernel1, cmap = 'viridis')
plt.title('2. Gaussian Kernel thủ công với sigma = 10')
plt.axis('off')

plt.subplot(2,3,3)
plt.imshow(final1, cmap = 'gray')
plt.title('3. Filtered Image with sigma = 10')
plt.axis('off')

plt.subplot(2,3,4)
plt.imshow(img_original, cmap = 'gray')
plt.title('4. Original image')
plt.axis('off')

plt.subplot(2,3,5)
plt.imshow(gaussian_kernel2, cmap = 'viridis')
plt.title('5. Gaussian Kernel thủ công với sigma = 20')
plt.axis('off')

plt.subplot(2,3,6)
plt.imshow(final2, cmap = 'gray')
plt.title('6. Filtered Image with sigma = 10')
plt.axis('off')

plt.tight_layout()
plt.show()

# Nhận xét: Với sigma lớn hơn thì Ig làm mờ mạnh hơn tức xoá nhiều
# các tần số cao hơn, cho nên I - Ig lại giữ lại dải tần rộng hơn
# -> Các viền sáng tối nổi rất rõ (halo effect)
