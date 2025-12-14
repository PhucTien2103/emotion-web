# -*- coding: utf-8 -*-
"""
Kiến trúc CNNEmotionNet - Custom CNN cho Emotion Recognition
Được trích xuất từ các file: DoAn .ipynb, demo_model4567.ipynb, pre23.py
"""

import torch
import torch.nn as nn


class CNNEmotionNet(nn.Module):
    """
    Kiến trúc CNN tùy chỉnh cho nhận diện cảm xúc

    Cấu trúc:
    - 3 lớp Conv2d: 32 → 64 → 128 channels
    - BatchNorm + ReLU + MaxPool2d sau mỗi Conv
    - Classifier: Linear(256) → Linear(num_classes)
    - Dropout 0.5
    """

    def __init__(self, in_channels, num_classes, image_size):
        super(CNNEmotionNet, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(128),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Tính toán feature dimension động
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, image_size, image_size)
            feat = self.features(dummy)
            feature_dim = feat.view(1, -1).shape[1]

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
