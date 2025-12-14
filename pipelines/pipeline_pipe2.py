# -*- coding: utf-8 -*-
"""
Pipeline xử lý ảnh cho model:
- best_mobilenetv2_strong_pipe2.pth

Pipeline này tương ứng với pre23.py (pipeline_frequency)
Sử dụng pipeline frequency: FFT high-frequency emphasis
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


def highfreq_emphasis_fft(img, D0=18, a=0.5, b=1.5, return_steps=False):
    """
    High-frequency emphasis sử dụng FFT

    Args:
        img: Ảnh grayscale (numpy array)
        D0: Cutoff frequency (mặc định 18)
        a: Hệ số a (mặc định 0.5)
        b: Hệ số b (mặc định 1.5)
        return_steps: Nếu True, trả về dict chứa các bước trung gian

    Returns:
        - Nếu return_steps=False: Ảnh đã được xử lý (numpy array uint8)
        - Nếu return_steps=True: Dict chứa 'final' và 'steps' với các bước trung gian
    """
    f = img.astype(np.float32) / 255.0
    f_log = np.log1p(f)

    # Bước 1: Log transform (normalize để hiển thị)
    f_log_display = cv2.normalize(
        f_log, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX).astype(np.uint8)

    M, N = f_log.shape
    P = cv2.getOptimalDFTSize(M * 2)
    Q = cv2.getOptimalDFTSize(N * 2)

    padded = np.zeros((P, Q), dtype=np.float32)
    padded[:M, :N] = f_log

    x = np.arange(P).reshape(P, 1)
    y = np.arange(Q).reshape(1, Q)
    mask_shift = ((x + y) % 2) * 2 - 1
    padded_shift = padded * mask_shift

    dft = cv2.dft(padded_shift, flags=cv2.DFT_COMPLEX_OUTPUT)

    u = np.arange(P) - P / 2
    v = np.arange(Q) - Q / 2
    U, V = np.meshgrid(u, v, indexing="ij")
    D = np.sqrt(U**2 + V**2)

    GLPF = np.exp(-(D**2) / (2 * (D0**2)))
    GHPF = 1.0 - GLPF
    H = a + b * GHPF

    H2 = np.repeat(H[:, :, np.newaxis], 2, axis=2)
    G = dft * H2

    # Bước 2: High-frequency emphasis filter (lấy magnitude của G để hiển thị)
    G_magnitude = np.sqrt(G[:, :, 0]**2 + G[:, :, 1]**2)
    G_magnitude_display = cv2.normalize(
        G_magnitude[:M, :N], None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX).astype(np.uint8)

    inv = cv2.idft(G, flags=cv2.DFT_SCALE)
    inv_shift = inv[:, :, 0] * mask_shift

    g = inv_shift[:M, :N]

    g = np.expm1(g)
    g = np.clip(g, 0, None)

    # Bước 3: IFFT (sau expm1, normalize để hiển thị)
    g_ifft_display = cv2.normalize(
        g, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX).astype(np.uint8)

    g_norm = cv2.normalize(g, None, alpha=0, beta=255,
                           norm_type=cv2.NORM_MINMAX)
    out = g_norm.astype(np.uint8)

    # Bước 4: Normalize (đã là out)

    if return_steps:
        return {
            'final': out,
            'steps': {
                'log_transform': f_log_display,
                'highfreq_filter': G_magnitude_display,
                'ifft': g_ifft_display,
                'normalize': out
            }
        }
    else:
        return out


def pipeline_frequency(gray, target_size=48, return_steps=False):
    """
    Pipeline xử lý frequency cho pipe2:
    1. Crop mặt hoặc center và resize
    2. High-frequency emphasis FFT

    Args:
        gray: Ảnh grayscale (numpy array)
        target_size: Kích thước đầu ra (mặc định 48x48)
        return_steps: Nếu True, trả về dict chứa các bước trung gian

    Returns:
        - Nếu return_steps=False: Ảnh đã được xử lý (numpy array uint8)
        - Nếu return_steps=True: Dict chứa 'final' và 'steps' với các bước trung gian
    """
    # Bước 1: Crop face/center và resize
    img_cropped_resized = crop_face_or_center(gray, target_size)

    # Bước 2-5: High-frequency emphasis FFT
    result = highfreq_emphasis_fft(
        img_cropped_resized, D0=18, a=0.5, b=1.5, return_steps=return_steps)

    if return_steps:
        # Thêm bước crop+resize vào đầu
        steps = result['steps']
        steps['crop_resize'] = img_cropped_resized
        # Sắp xếp lại thứ tự: crop_resize, log_transform, highfreq_filter, ifft, normalize
        ordered_steps = {
            'crop_resize': steps['crop_resize'],
            'log_transform': steps['log_transform'],
            'highfreq_filter': steps['highfreq_filter'],
            'ifft': steps['ifft'],
            'normalize': steps['normalize']
        }
        return {
            'final': result['final'],
            'steps': ordered_steps
        }
    else:
        return result


def process_image(image_path_or_array, return_steps=False):
    """
    Xử lý ảnh theo pipeline 2 (frequency)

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

    return pipeline_frequency(gray, target_size=48, return_steps=return_steps)
