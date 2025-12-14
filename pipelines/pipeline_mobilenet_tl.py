# -*- coding: utf-8 -*-
"""
Pipeline xử lý ảnh cho model:
- best_mobilenetv2_tl.pth

Pipeline này tương ứng với notebookmobile.ipynb
Sử dụng pipeline nhẹ: crop face/center, resize, và equalizeHist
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
        x1 = max(0, cx - side // 2)
        y1 = max(0, cy - side // 2)
        face = gray[y1:y1+side, x1:x1+side]

    face = cv2.resize(face, (target_size, target_size),
                      interpolation=cv2.INTER_AREA)
    return face


def pipeline_light(gray, target_size=48, return_steps=False):
    """
    Pipeline xử lý nhẹ cho MobileNetV2 TL:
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
        gray,
        scaleFactor=1.3,
        minNeighbors=3,
        minSize=(20, 20)
    )

    if len(faces) > 0:
        x, y, fw, fh = max(faces, key=lambda r: r[2] * r[3])
        img_crop = gray[y:y+fh, x:x+fw]
    else:
        side = min(h, w)
        cx, cy = w // 2, h // 2
        x1 = max(0, cx - side // 2)
        y1 = max(0, cy - side // 2)
        img_crop = gray[y1:y1+side, x1:x1+side]

    # Bước 2: Resize về target_size
    img_resized = cv2.resize(
        img_crop, (target_size, target_size), interpolation=cv2.INTER_AREA)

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
    Xử lý ảnh theo pipeline nhẹ cho MobileNetV2 TL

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
