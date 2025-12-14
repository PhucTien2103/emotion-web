# -*- coding: utf-8 -*-
"""
Pipeline xử lý ảnh cho model:
- ens_combo_mobilenetv2_tl_pipe2light_p1_12_p2_38.pth

Pipeline này lấy nguyên văn từ fer-combo-cnn-mnet-colab-v2-eplus50.ipynb
Sử dụng pipeline light: crop face/center, resize, và equalizeHist
"""

import cv2
import numpy as np

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def crop_face_or_center(gray, target_size=48):
    h, w = gray.shape[:2]
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.3, minNeighbors=3, minSize=(20, 20))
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


def pipeline_light(gray, target_size=48, return_steps=False):
    """
    Pipeline xử lý light cho ens_combo_mobilenetv2_tl_pipe2light:
    1. Crop mặt hoặc center
    2. Resize về target_size
    3. EqualizeHist để cân bằng histogram

    Args:
        gray: Ảnh grayscale (numpy array)
        target_size: Kích thước đầu ra (mặc định 48x48)
        return_steps: Nếu True, trả về dict chứa các bước trung gian

    Returns:
        - Nếu return_steps=False: Ảnh đã được xử lý (numpy array uint8)
        - Nếu return_steps=True: Dict chứa 'final' và 'steps' với các bước trung gian
    """
    # Bước 1: Crop face/center (trước khi resize)
    h, w = gray.shape[:2]
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.3, minNeighbors=3, minSize=(20, 20))

    if len(faces) > 0:
        x, y, fw, fh = max(faces, key=lambda r: r[2] * r[3])
        img_crop = gray[y:y+fh, x:x+fw]
    else:
        side = min(h, w)
        cx, cy = w // 2, h // 2
        half = side // 2
        x1 = max(0, cx - half)
        y1 = max(0, cy - half)
        img_crop = gray[y1:y1+side, x1:x1+side]

    # Bước 2: Resize về target_size
    img_resized = cv2.resize(img_crop, (target_size, target_size),
                             interpolation=cv2.INTER_AREA)

    # Bước 3: EqualizeHist
    img_eq = cv2.equalizeHist(img_resized)

    if return_steps:
        return {
            'final': img_eq,
            'steps': {
                'crop': img_crop,
                'resize': img_resized,
                'equalizeHist': img_eq
            }
        }
    else:
        return img_eq


def process_image(image_path_or_array, return_steps=False):
    """
    Xử lý ảnh theo pipeline light cho ens_combo_mobilenetv2_tl_pipe2light_p1_12_p2_38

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

    return pipeline_light(gray, target_size=48, return_steps=return_steps)
