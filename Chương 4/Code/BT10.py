import cv2
import matplotlib.pyplot as plt
import numpy as np
import os
dir_path = os.path.dirname(os.path.abspath(__file__))
img_path = os.path.join(dir_path,'..', 'img', 'grayguitar.jpg')
img_original = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
img = cv2.resize(img_original, (256, 256))
F = np.fft.fft2(img)
img_f  = np.fft.fftshift(F)
m, n = img.shape
u

