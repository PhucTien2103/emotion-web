# -*- coding: utf-8 -*-
"""
Pipeline xử lý ảnh cho model:
- best_mobilenetv2_strong_pipe3.pth

Pipeline này tương ứng với pipeline3_full_nhung_k_co_demo__v.ipynb
Sử dụng pipeline spatial: Median + Gamma + CLAHE + Gaussian + Sharpen
"""

import cv2
import numpy as np

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def crop_face_or_center(gray, target_size=48):
    """
    Cắt mặt hoặc lấy vùng trung tâm nếu không phát hiện được mặt

    Args:
        gray: Ảnh grayscale (numpy array)
        target_size: Kích thước đầu ra (mặc định 48x48)

    Returns:
        Ảnh đã được cắt và resize
    """
    h, w = gray.shape[:2]
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=3,
        minSize=(20, 20)
    )

    if len(faces) > 0:
        x, y, fw, fh = max(faces, key=lambda r: r[2] * r[3])
        face = gray[y:y+fh, x:x+fw]
    else:
        side = min(h, w)
        cx, cy = w // 2, h // 2
        half = side // 2
        x1 = max(0, cx - half)
        y1 = max(0, cy - half)
        face = gray[y1:y1+side, x1:x1+side]

    face = cv2.resize(face, (target_size, target_size),
                      interpolation=cv2.INTER_AREA)
    return face


def pipeline_spatial(gray, target_size=48, gamma=0.7, return_steps=False):
    """
    Pipeline xử lý spatial cho pipe3:
    1. Crop mặt hoặc center
    2. Median blur để giảm noise
    3. Gamma correction
    4. CLAHE (Contrast Limited Adaptive Histogram Equalization)
    5. Gaussian blur
    6. Sharpen (unsharp masking)

    Args:
        gray: Ảnh grayscale (numpy array)
        target_size: Kích thước đầu ra (mặc định 48x48)
        gamma: Hệ số gamma correction (mặc định 0.7)
        return_steps: Nếu True, trả về dict chứa các bước trung gian

    Returns:
        - Nếu return_steps=False: Ảnh đã được xử lý (numpy array uint8)
        - Nếu return_steps=True: Dict chứa 'final' và 'steps' với các bước trung gian
    """
    # Crop mặt / center
    img = crop_face_or_center(gray, target_size)

    # Median để giảm noise muối tiêu
    img_med = cv2.medianBlur(img, 3)

    # Gamma correction (làm sáng vùng tối)
    img_norm = img_med.astype(np.float32) / 255.0
    img_gamma = np.power(img_norm, gamma)
    img_gamma = np.clip(img_gamma * 255.0, 0, 255).astype(np.uint8)

    # CLAHE tăng tương phản cục bộ
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_clahe = clahe.apply(img_gamma)

    # Gaussian blur nhẹ
    img_gauss = cv2.GaussianBlur(img_clahe, (3, 3), 0)

    # Sharpen (unsharp masking)
    blur = cv2.GaussianBlur(img_gauss, (3, 3), 0)
    sharp = cv2.addWeighted(img_gauss, 1.5, blur, -0.5, 0)
    sharp = np.clip(sharp, 0, 255).astype(np.uint8)

    if return_steps:
        return {
            'final': sharp,
            'steps': {
                'median': img_med,
                'gamma': img_gamma,
                'clahe': img_clahe,
                'gaussian': img_gauss,
                'sharpen': sharp
            }
        }
    else:
        return sharp


def process_image(image_path_or_array, return_steps=False):
    """
    Xử lý ảnh theo pipeline spatial cho best_mobilenetv2_strong_pipe3

    Args:
        image_path_or_array: Đường dẫn ảnh (str) hoặc mảng numpy (grayscale)
        return_steps: Nếu True, trả về dict chứa các bước trung gian

    Returns:
        - Nếu return_steps=False: Ảnh đã xử lý (numpy array uint8)
        - Nếu return_steps=True: Dict chứa 'final' và 'steps' với các bước trung gian
    """
    if isinstance(image_path_or_array, str):
        gray = cv2.imread(image_path_or_array, cv2.IMREAD_GRAYSCALE)
    else:
        gray = image_path_or_array

    if gray is None:
        raise ValueError("Không thể đọc ảnh")

    return pipeline_spatial(gray, target_size=48, gamma=0.7, return_steps=return_steps)
