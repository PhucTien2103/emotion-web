# -*- coding: utf-8 -*-
"""
Kiến trúc MobileNetV2 - Transfer Learning cho Emotion Recognition
Được trích xuất từ các file: DoAn .ipynb, demo_model4567.ipynb, pre23.py
"""

import torch
import torch.nn as nn
from torchvision import models


def build_mobilenet_v2(num_classes):
    """
    Xây dựng MobileNetV2 với transfer learning

    Args:
        num_classes: Số lượng classes (cảm xúc) cần phân loại

    Returns:
        MobileNetV2 model với classifier được tùy chỉnh
    """
    model = models.mobilenet_v2(
        weights=models.MobileNet_V2_Weights.IMAGENET1K_V1
    )

    # Freeze tất cả features ban đầu (transfer learning)
    for param in model.features.parameters():
        param.requires_grad = False

    # Lấy số channels của layer cuối
    last_channel = model.last_channel

    # Tùy chỉnh classifier
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Linear(last_channel, 128),
        nn.ReLU(),
        nn.Dropout(p=0.5),
        nn.Linear(128, num_classes)
    )

    return model


def build_mobilenet_v2_partial_freeze(num_classes):
    """
    Xây dựng MobileNetV2 với freeze một phần layers (chỉ freeze layers 0, 1, 2)
    Được sử dụng trong DoAn .ipynb

    Args:
        num_classes: Số lượng classes (cảm xúc) cần phân loại

    Returns:
        MobileNetV2 model với một phần features được freeze
    """
    model = models.mobilenet_v2(
        weights=None)  # Hoặc pretrained=True trong phiên bản cũ

    # Freeze một phần: chỉ freeze layers 0, 1, 2 trong features
    for name, param in model.features.named_parameters():
        if "0." in name or "1." in name or "2." in name:
            param.requires_grad = False
        else:
            param.requires_grad = True

    last_channel = model.last_channel

    model.classifier = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Linear(last_channel, 128),
        nn.ReLU(),
        nn.Dropout(p=0.5),
        nn.Linear(128, num_classes)
    )

    return model
