# -*- coding: utf-8 -*-
"""
File kết nối model đã load với pipeline và hệ thống web
Quản lý việc load model, xử lý ảnh qua pipeline, và dự đoán
"""

from torchvision import transforms
# Import các pipeline
from pipelines.pipeline_pipe2 import process_image as process_image_pipe2
from pipelines.pipeline_best_cnn_pipe3 import process_image as process_image_best_cnn_pipe3
from pipelines.pipeline_best_mobilenetv2_strong_pipe3 import process_image as process_image_best_mobilenetv2_strong_pipe3
from pipelines.pipeline_efficientnet import process_image as process_image_efficientnet
from pipelines.pipeline_mobilenet_tl import process_image as process_image_mobilenet_tl
from pipelines.pipeline_ens_combo_cnn_pipe3 import process_image as process_image_ens_combo_cnn_pipe3
from pipelines.pipeline_ens_combo_mobilenetv2_tl_pipe2light import process_image as process_image_ens_combo_mobilenetv2_tl_pipe2light

from models_core.mobilenet_arch import build_mobilenet_v2
from models_core.cnn_arch import CNNEmotionNet
from torchvision import models
import torch
import numpy as np
from PIL import Image
from pathlib import Path
import sys
import os

# Thêm đường dẫn để import từ pipelines và models_core
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# Định nghĩa các classes cảm xúc (theo thứ tự trong dataset)
EMOTION_CLASSES = ['angry', 'disgust', 'fear',
                   'happy', 'neutral', 'sad', 'surprise']
NUM_CLASSES = len(EMOTION_CLASSES)

# Mapping model names với pipeline và kiến trúc
MODEL_CONFIG = {
    # Models sử dụng pipeline pipe2 (frequency) - từ pre23.py
    'best_mobilenetv2_strong_pipe2': {
        'arch': 'mobilenet',
        'pipeline': 'pipe2',
        'image_size': 224,
        'in_channels': 3
    },
    # Models sử dụng pipeline pipe3 (spatial) - từ pipeline3_full_nhung_k_co_demo__v.ipynb
    'best_mobilenetv2_strong_pipe3': {
        'arch': 'mobilenet',
        'pipeline': 'best_mobilenetv2_strong_pipe3',
        'image_size': 224,
        'in_channels': 3
    },
    'best_cnn_pipe3': {
        'arch': 'mobilenet',
        'pipeline': 'best_cnn_pipe3',
        'image_size': 224,
        'in_channels': 3
    },
    # Model sử dụng pipeline efficientnet (light) - từ efficientnet-b0-pipeline-nh.ipynb
    'best_efficientnet_b0_tl': {
        'arch': 'efficientnet',
        'pipeline': 'efficientnet',
        'image_size': 224,
        'in_channels': 3
    },
    # Model sử dụng pipeline mobilenet_tl (light + equalizeHist) - từ notebookmobile.ipynb
    'best_mobilenetv2_tl': {
        'arch': 'mobilenet',
        'pipeline': 'mobilenet_tl',
        'image_size': 224,
        'in_channels': 3
    },
    # Model ensemble CNN pipe3 - từ fer-combo-cnn-mnet-colab-v2-eplus50.ipynb
    'ens_combo_cnn_pipe3_e45': {
        'arch': 'cnn',
        'pipeline': 'ens_combo_cnn_pipe3',
        'image_size': 48,
        'in_channels': 1
    },
    # Model ensemble MobileNetV2 TL pipe2light - từ fer-combo-cnn-mnet-colab-v2-eplus50.ipynb
    'ens_combo_mobilenetv2_tl_pipe2light_p1_12_p2_38': {
        'arch': 'mobilenet',
        'pipeline': 'ens_combo_mobilenetv2_tl_pipe2light',
        'image_size': 224,
        'in_channels': 3
    }
}


class ModelLoader:
    """
    Class quản lý việc load model và thực hiện dự đoán
    """

    def __init__(self, model_name, model_dir='models', device=None):
        """
        Khởi tạo ModelLoader

        Args:
            model_name: Tên model (ví dụ: 'best_mobilenetv2_strong_pipe3')
            model_dir: Thư mục chứa các file model .pth
            device: Device để chạy model (None = auto detect)
        """
        self.model_name = model_name
        self.model_dir = Path(model_dir)

        if device is None:
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        # Lấy config của model
        if model_name not in MODEL_CONFIG:
            raise ValueError(f"Model '{model_name}' không có trong MODEL_CONFIG. "
                             f"Các model hỗ trợ: {list(MODEL_CONFIG.keys())}")

        self.config = MODEL_CONFIG[model_name]
        self.model = None
        self.idx2class = {i: c for i, c in enumerate(EMOTION_CLASSES)}

        # Transform cho inference (sau khi đã xử lý qua pipeline)
        if self.config['in_channels'] == 1:
            # Model CNN sử dụng grayscale 1 channel
            self.transform = transforms.Compose([
                transforms.Grayscale(num_output_channels=1),
                transforms.Resize(
                    (self.config['image_size'], self.config['image_size'])),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5])
            ])
        else:
            # Model MobileNet/EfficientNet sử dụng RGB 3 channels
            self.transform = transforms.Compose([
                transforms.Grayscale(num_output_channels=3),
                transforms.Resize(
                    (self.config['image_size'], self.config['image_size'])),
                transforms.ToTensor()
            ])

    def load_model(self):
        """
        Load model từ file .pth với tự động detect kiến trúc
        """
        model_path = self.model_dir / f"{self.model_name}.pth"

        if not model_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file model: {model_path}")

        # Load state_dict để kiểm tra kiến trúc thực tế
        state_dict = torch.load(model_path, map_location=self.device)
        state_dict_keys = list(state_dict.keys())

        # Tự động detect kiến trúc từ state_dict keys
        # MobileNetV2 có các đặc điểm:
        # - Keys chứa "features.12", "features.13", "features.14" (inverted residual blocks)
        # - Keys chứa "features.X.conv" (depthwise separable conv)
        # - Classifier có shape [128, 1280] hoặc tương tự
        is_mobilenet = (
            any('features.12' in key or 'features.13' in key or 'features.14' in key
                for key in state_dict_keys) or
            any('.conv.0.0.weight' in key or '.conv.1.0.weight' in key
                for key in state_dict_keys) or
            any('classifier.1.weight' in key for key in state_dict_keys)
        )

        # CNNEmotionNet có các đặc điểm:
        # - Keys đơn giản: "features.0.weight", "features.2.weight", "features.4.weight"
        # - Không có "features.X.conv" phức tạp
        # - Classifier có shape [256, feature_dim]
        is_cnn = (
            any('features.0.weight' in key or 'features.2.weight' in key or
                'features.4.weight' in key for key in state_dict_keys) and
            not any('.conv.0.0.weight' in key for key in state_dict_keys) and
            not any(
                'features.12' in key or 'features.13' in key for key in state_dict_keys) and
            # Không phải EfficientNet
            not any('features.0.0.block' in key for key in state_dict_keys)
        )

        # EfficientNet-B0 có các đặc điểm:
        # - Keys chứa "features.0.0.block" (MBConv blocks)
        # - Keys chứa "features.X.X.block" (nested block structure)
        # - Classifier có shape [num_classes, 1280] hoặc tương tự
        is_efficientnet = (
            any('features.0.0.block' in key for key in state_dict_keys) or
            any('features.1.0.block' in key for key in state_dict_keys) or
            any('features.2.0.block' in key for key in state_dict_keys) or
            any('classifier.1.weight' in key and 'classifier.3.weight' in key for key in state_dict_keys)
        )

        # Xác định kiến trúc thực tế
        if is_efficientnet:
            detected_arch = 'efficientnet'
        elif is_mobilenet:
            detected_arch = 'mobilenet'
        elif is_cnn:
            detected_arch = 'cnn'
        else:
            # Fallback: dùng config nếu không detect được
            detected_arch = self.config['arch']
            print(
                f"⚠️  Không thể tự động detect kiến trúc, sử dụng config: {detected_arch}")

        # Cảnh báo nếu kiến trúc thực tế khác với config
        if detected_arch != self.config['arch']:
            print(f"⚠️  Cảnh báo: Model '{self.model_name}' có kiến trúc thực tế là '{detected_arch}', "
                  f"không phải '{self.config['arch']}' trong config. Đang tự động sửa...")

        # Tạo model theo kiến trúc thực tế
        if self.model_name == 'best_cnn_pipe3' or self.model_name == 'ens_combo_cnn_pipe3_e45':

            # ✅ CNN THUẦN – KHÔNG DÙNG MOBILENET
            self.model = CNNEmotionNet(
                in_channels=self.config['in_channels'],
                num_classes=NUM_CLASSES,
                image_size=self.config['image_size']
            ).to(self.device)

        elif detected_arch == 'mobilenet':

            base = build_mobilenet_v2(NUM_CLASSES)

            # ✅ 3 MobileNet chuẩn: classifier 1280 → 128 → 7
            base.classifier = torch.nn.Sequential(
                torch.nn.Linear(1280, 128),
                torch.nn.Linear(128, NUM_CLASSES)
            )

            self.model = base.to(self.device)

        elif detected_arch == 'efficientnet':

            from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
            weights = EfficientNet_B0_Weights.IMAGENET1K_V1
            eff_model = efficientnet_b0(weights=weights)

            in_features = eff_model.classifier[1].in_features
            eff_model.classifier = torch.nn.Sequential(
                torch.nn.Dropout(0.4),
                torch.nn.Linear(in_features, 256),
                torch.nn.ReLU(),
                torch.nn.Dropout(0.4),
                torch.nn.Linear(256, NUM_CLASSES)
            )

            self.model = eff_model.to(self.device)

        else:
            raise ValueError(f"Kiến trúc '{detected_arch}' không được hỗ trợ")

    def preprocess_image(self, image_input, return_steps=False):
        """
        Xử lý ảnh qua pipeline tương ứng

        Args:
            image_input: Có thể là:
                - Đường dẫn file (str/Path)
                - PIL Image
                - numpy array (grayscale)
            return_steps: Nếu True, trả về dict chứa các bước trung gian (chỉ hỗ trợ cho best_cnn_pipe3)

        Returns:
            - Nếu return_steps=False: PIL Image đã được xử lý qua pipeline
            - Nếu return_steps=True: Dict chứa 'final' (PIL Image) và 'steps' (dict các bước trung gian)
        """
        # Xử lý ảnh qua pipeline tương ứng
        pipeline_name = self.config['pipeline']

        # Đọc ảnh nếu là đường dẫn
        if isinstance(image_input, (str, Path)):
            result = self._process_pipeline(
                image_input, pipeline_name, return_steps=return_steps)
        elif isinstance(image_input, Image.Image):
            # Nếu là PIL Image, chuyển sang numpy array
            img_array = np.array(image_input.convert('L'))
            result = self._process_pipeline(
                img_array, pipeline_name, return_steps=return_steps)
        elif isinstance(image_input, np.ndarray):
            # Nếu là numpy array
            result = self._process_pipeline(
                image_input, pipeline_name, return_steps=return_steps)
        else:
            raise ValueError(
                f"Định dạng ảnh không được hỗ trợ: {type(image_input)}")

        if return_steps and isinstance(result, dict):
            # Chuyển các bước trung gian thành PIL Image
            steps_pil = {}
            for step_name, step_img in result['steps'].items():
                steps_pil[step_name] = Image.fromarray(step_img, mode='L')
            final_pil = Image.fromarray(result['final'], mode='L')
            return {
                'final': final_pil,
                'steps': steps_pil
            }
        else:
            # Chuyển numpy array thành PIL Image
            if isinstance(result, dict):
                processed = result['final']
            else:
                processed = result
            img_pil = Image.fromarray(processed, mode='L')
            return img_pil

    def _process_pipeline(self, image_input, pipeline_name, return_steps=False):
        """
        Xử lý ảnh qua pipeline tương ứng

        Args:
            image_input: Đường dẫn file (str/Path) hoặc numpy array
            pipeline_name: Tên pipeline ('pipe2', 'best_cnn_pipe3', 'best_mobilenetv2_strong_pipe3', 'efficientnet', 'mobilenet_tl')
            return_steps: Nếu True, trả về dict chứa các bước trung gian (chỉ hỗ trợ cho best_cnn_pipe3)

        Returns:
            - Nếu return_steps=False: Numpy array uint8 đã được xử lý
            - Nếu return_steps=True và pipeline hỗ trợ: Dict chứa 'final' và 'steps'
        """
        # Xử lý pipeline tương ứng
        if pipeline_name == 'pipe2':
            return process_image_pipe2(image_input, return_steps=return_steps)
        elif pipeline_name == 'best_cnn_pipe3':
            return process_image_best_cnn_pipe3(image_input, return_steps=return_steps)
        elif pipeline_name == 'best_mobilenetv2_strong_pipe3':
            return process_image_best_mobilenetv2_strong_pipe3(image_input, return_steps=return_steps)
        elif pipeline_name == 'efficientnet':
            return process_image_efficientnet(image_input, return_steps=return_steps)
        elif pipeline_name == 'mobilenet_tl':
            return process_image_mobilenet_tl(image_input, return_steps=return_steps)
        elif pipeline_name == 'ens_combo_cnn_pipe3':
            return process_image_ens_combo_cnn_pipe3(image_input, return_steps=return_steps)
        elif pipeline_name == 'ens_combo_mobilenetv2_tl_pipe2light':
            return process_image_ens_combo_mobilenetv2_tl_pipe2light(image_input, return_steps=return_steps)
        else:
            raise ValueError(
                f"Pipeline '{pipeline_name}' không hợp lệ. Các pipeline hỗ trợ: pipe2, best_cnn_pipe3, best_mobilenetv2_strong_pipe3, efficientnet, mobilenet_tl, ens_combo_cnn_pipe3, ens_combo_mobilenetv2_tl_pipe2light")

    def predict(self, image_input, return_probs=False):
        """
        Dự đoán cảm xúc từ ảnh

        Args:
            image_input: Ảnh đầu vào (đường dẫn, PIL Image, hoặc numpy array)
            return_probs: Nếu True, trả về thêm xác suất của tất cả classes

        Returns:
            - Nếu return_probs=False: (emotion_label, confidence)
            - Nếu return_probs=True: (emotion_label, confidence, all_probs_dict)
        """
        if self.model is None:
            raise RuntimeError("Model chưa được load. Gọi load_model() trước.")

        # Xử lý ảnh qua pipeline
        processed_img = self.preprocess_image(image_input)

        # Chuyển sang đúng format cho transform
        if self.config['in_channels'] == 1:
            # Model CNN sử dụng grayscale 1 channel
            processed_img_input = processed_img.convert('L')
        else:
            # Model MobileNet/EfficientNet sử dụng RGB 3 channels
            processed_img_input = processed_img.convert('RGB')

        # Transform và chuyển thành tensor
        img_tensor = self.transform(
            processed_img_input).unsqueeze(0).to(self.device)

        # Dự đoán
        with torch.no_grad():
            logits = self.model(img_tensor)
            probs = torch.softmax(logits, dim=1)
            top_prob, top_idx = torch.max(probs, dim=1)

        emotion_label = self.idx2class[int(top_idx.item())]
        confidence = float(top_prob.item())

        if return_probs:
            all_probs = probs.cpu().numpy().flatten()
            probs_dict = {self.idx2class[i]: float(all_probs[i])
                          for i in range(len(EMOTION_CLASSES))}
            return emotion_label, confidence, probs_dict
        else:
            return emotion_label, confidence

    def predict_batch(self, image_list):
        """
        Dự đoán cho nhiều ảnh

        Args:
            image_list: List các ảnh (đường dẫn, PIL Image, hoặc numpy array)

        Returns:
            List các tuple (emotion_label, confidence)
        """
        results = []
        for img in image_list:
            result = self.predict(img)
            results.append(result)
        return results


def predict_with_model(model, processed_img, device, idx2class, transform):
    """
    Hàm dự đoán với model và ảnh đã được xử lý qua pipeline
    Dựa trên hàm predict_single_image() trong demo_model4567.ipynb

    Args:
        model: PyTorch model đã được load và ở eval mode
        processed_img: PIL Image đã được xử lý qua pipeline
        device: Device để chạy model (torch.device)
        idx2class: Dictionary mapping index -> class name
        transform: Transform để chuyển PIL Image thành tensor (transform_valtest)

    Returns:
        Tuple (emotion_label, confidence, all_probs_dict)
        - emotion_label: Tên cảm xúc dự đoán
        - confidence: Xác suất của cảm xúc dự đoán
        - all_probs_dict: Dictionary chứa xác suất của tất cả classes
    """
    model.eval()

    # Chuyển sang RGB (giống predict_single_image trong demo_model4567.ipynb)
    img = processed_img.convert("RGB")

    # Transform và chuyển thành tensor (giống transform_valtest)
    x = transform(img).unsqueeze(0).to(device)

    # Dự đoán (giống predict_single_image)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
        top_prob, top_idx = torch.max(probs, dim=1)

    # Lấy class và probability (giống predict_single_image)
    cls = idx2class[int(top_idx.item())]
    prob = float(top_prob.item())

    # Lấy xác suất của tất cả classes (thêm vào so với predict_single_image)
    all_probs = probs.cpu().numpy().flatten()
    all_probs_dict = {idx2class[i]: float(all_probs[i])
                      for i in range(len(idx2class))}

    return cls, prob, all_probs_dict


def load_model_for_inference(model_name, model_dir='models', device=None):
    """
    Hàm tiện ích để load model và trả về ModelLoader instance

    Args:
        model_name: Tên model
        model_dir: Thư mục chứa models
        device: Device để chạy model

    Returns:
        ModelLoader instance đã load model
    """
    loader = ModelLoader(model_name, model_dir, device)
    loader.load_model()
    return loader


# Ví dụ sử dụng
if __name__ == "__main__":
    # Test load model
    model_name = "best_mobilenetv2_strong_pipe3"
    loader = load_model_for_inference(model_name)

    # Test predict (cần có file ảnh test)
    # emotion, confidence = loader.predict("path/to/image.jpg")
    # print(f"Dự đoán: {emotion}, Confidence: {confidence:.4f}")
