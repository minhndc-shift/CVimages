import cv2
import matplotlib.pyplot as plt
import numpy as np
# Đọc ảnh đầu vào dạng ảnh xám
img_original = cv2.imread('Chương 4/img/monochrome-view-person-playing-electric-guitar.jpg', cv2.IMREAD_GRAYSCALE)
# Định nghĩa hàm thêm nhiễu muối tiêu
def add_noisy(image, prob):
    img_noisy = np.copy(image)
    h,w = image.shape
    # Sinh ma trận ngẫu nhiên để biết điểm ảnh nào thay thế bằng nhiễu
    rdm = np.random.rand(h,w)
    # Vị trí rdm < prob/2 -> Thế bằng nhiễu tiêu
    img_noisy[rdm < prob/2] = 0
    # Vị trí rdm > prob/s -> Thế bằng nhiễu muối
    img_noisy[rdm >= prob/2 and rdm < prob] = 255
    return img_noisy
img_noisy = add_noisy(img_original, 0.05)
# Sử dụng hàm có sẵn để lọc ảnh bằng bộ lọc trung vị có sẵn
img_3 = cv2.medianBlur(img_noisy, 3)
img_5 = cv2.medianBlur(img_noisy, 5)

