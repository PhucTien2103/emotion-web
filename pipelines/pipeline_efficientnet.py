# -*- coding: utf-8 -*-
"""
Pipeline xử lý ảnh cho model:
- best_efficientnet_b0_tl.pth

Pipeline này tương ứng với efficientnet-b0-pipeline-nh.ipynb
Sử dụng pipeline nhẹ: chỉ crop face/center và resize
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


def pipeline_light(gray, target_size=48, return_steps=False):
    """
    Pipeline xử lý nhẹ cho EfficientNet:
    1. Crop mặt hoặc center
    2. Resize về target_size

    Args:
        gray: Ảnh grayscale (numpy array)
        target_size: Kích thước đầu ra (mặc định 48x48)
        return_steps: Nếu True, trả về dict chứa các bước trung gian

    Returns:
        - Nếu return_steps=False: Ảnh đã được xử lý (numpy array uint8)
        - Nếu return_steps=True: Dict chứa 'final' và 'steps' với các bước trung gian
    """
    # Lấy ảnh crop trước khi resize (bước 1: crop face/center)
    h, w = gray.shape[:2]
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=3,
        minSize=(20, 20)
    )

    if len(faces) > 0:
        x, y, fw, fh = max(faces, key=lambda r: r[2] * r[3])
        img_crop_before_resize = gray[y:y+fh, x:x+fw]
    else:
        side = min(h, w)
        cx, cy = w // 2, h // 2
        half = side // 2
        x1 = max(0, cx - half)
        y1 = max(0, cy - half)
        img_crop_before_resize = gray[y1:y1+side, x1:x1+side]

    # Resize về target_size (bước 2: resize)
    img_resized = cv2.resize(
        img_crop_before_resize, (target_size, target_size), interpolation=cv2.INTER_AREA)

    if return_steps:
        return {
            'final': img_resized,
            'steps': {
                'crop': img_crop_before_resize,
                'resize': img_resized
            }
        }
    else:
        return img_resized


def process_image(image_path_or_array, return_steps=False):
    """
    Xử lý ảnh theo pipeline nhẹ cho EfficientNet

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
