# -*- coding: utf-8 -*-
"""
Flask Application - Trung tâm của hệ thống Emotion Recognition Web
"""

import os
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
from PIL import Image
import numpy as np
from pathlib import Path
import torch
import base64
import io

from models_core.loader import ModelLoader, load_model_for_inference, predict_with_model

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}

# Tạo thư mục uploads nếu chưa có
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Cache để lưu các model đã load (tránh load lại nhiều lần)
model_cache = {}


def allowed_file(filename):
    """Kiểm tra file có đúng định dạng không"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower(
           ) in app.config['ALLOWED_EXTENSIONS']


def get_model_loader(model_name):
    """
    Lấy ModelLoader từ cache hoặc load mới

    Args:
        model_name: Tên model cần load

    Returns:
        ModelLoader instance
    """
    if model_name not in model_cache:
        print(f"🔄 Đang load model: {model_name}")
        loader = load_model_for_inference(model_name, model_dir='models')
        model_cache[model_name] = loader
        print(f"✅ Đã load và cache model: {model_name}")
    else:
        print(f"✅ Sử dụng model từ cache: {model_name}")

    return model_cache[model_name]


def pil_image_to_base64(pil_img):
    """
    Chuyển đổi PIL Image thành base64 string để gửi qua JSON
    
    Args:
        pil_img: PIL Image
    
    Returns:
        Base64 string (data URI format)
    """
    buffered = io.BytesIO()
    pil_img.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return f"data:image/png;base64,{img_str}"


@app.route('/')
def index():
    """Trang chủ - hiển thị giao diện upload ảnh (cho tập test)"""
    return render_template('index.html')


@app.route('/real-image')
def real_image():
    """Trang upload ảnh thực tế - hiển thị kết quả từ tất cả models (không so sánh)"""
    return render_template('real_image.html')


@app.route('/api/models', methods=['GET'])
def get_available_models():
    """
    API trả về danh sách các model có sẵn

    Returns:
        JSON chứa danh sách models
    """
    from models_core.loader import MODEL_CONFIG

    models_info = []
    for model_name, config in MODEL_CONFIG.items():
        models_info.append({
            'name': model_name,
            'arch': config['arch'],
            'pipeline': config['pipeline']
        })

    return jsonify({
        'success': True,
        'models': models_info,
        'total': len(models_info)
    })


@app.route('/api/test-images', methods=['GET'])
def get_test_images():
    """
    API trả về danh sách các file ảnh trong thư mục uploads/test

    Returns:
        JSON chứa danh sách tên file ảnh trong uploads/test
    """
    test_dir = os.path.join(app.config['UPLOAD_FOLDER'], 'test')

    if not os.path.exists(test_dir):
        return jsonify({
            'success': False,
            'error': 'Thư mục test không tồn tại'
        }), 404

    test_images = []

    # Quét tất cả file ảnh trong thư mục test và các thư mục con
    for root, dirs, files in os.walk(test_dir):
        for file in files:
            if allowed_file(file):
                # Lấy đường dẫn tương đối từ uploads/test
                rel_path = os.path.relpath(os.path.join(root, file), test_dir)
                # Chuyển thành forward slash cho web
                rel_path = rel_path.replace('\\', '/')
                test_images.append({
                    'filename': file,
                    'path': rel_path,
                    'full_path': os.path.join(root, file)
                })

    return jsonify({
        'success': True,
        'images': test_images,
        'total': len(test_images)
    })


def is_file_in_test_folder(filename):
    """
    Kiểm tra xem file có tồn tại trong thư mục uploads/test không
    (Case-insensitive)

    Args:
        filename: Tên file cần kiểm tra

    Returns:
        True nếu file tồn tại trong uploads/test, False nếu không
    """
    test_dir = os.path.join(app.config['UPLOAD_FOLDER'], 'test')

    if not os.path.exists(test_dir):
        return False

    filename_lower = filename.lower()
    
    # Tìm file trong tất cả thư mục con của uploads/test
    for root, dirs, files in os.walk(test_dir):
        for file in files:
            if file.lower() == filename_lower:
                return True

    return False


@app.route('/api/predict', methods=['POST'])
def predict():
    """
    API nhận ảnh và model name, trả về kết quả dự đoán

    Request:
        - file: File ảnh (multipart/form-data)
        - model_name: Tên model để sử dụng

    Returns:
        JSON chứa kết quả dự đoán
    """
    try:
        # Kiểm tra có file không
        if 'file' not in request.files:
            return jsonify({
                'success': False,
                'error': 'Không tìm thấy file ảnh'
            }), 400

        file = request.files['file']

        # Kiểm tra file có được chọn không
        if file.filename == '':
            return jsonify({
                'success': False,
                'error': 'Chưa chọn file ảnh'
            }), 400

        # Kiểm tra định dạng file
        if not allowed_file(file.filename):
            return jsonify({
                'success': False,
                'error': f'Định dạng file không được hỗ trợ. Chỉ chấp nhận: {", ".join(app.config["ALLOWED_EXTENSIONS"])}'
            }), 400

        # Lấy model name từ request
        model_name = request.form.get(
            'model_name', 'best_mobilenetv2_strong_pipe3')

        # Kiểm tra model name có hợp lệ không
        from models_core.loader import MODEL_CONFIG
        if model_name not in MODEL_CONFIG:
            return jsonify({
                'success': False,
                'error': f'Model "{model_name}" không tồn tại. Các model có sẵn: {", ".join(MODEL_CONFIG.keys())}'
            }), 400

        # Lưu file tạm
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        try:
            # Load model
            loader = get_model_loader(model_name)

            # Xử lý ảnh qua pipeline
            processed_img = loader.preprocess_image(filepath)

            # Dự đoán
            emotion_label, confidence, all_probs = predict_with_model(
                model=loader.model,
                processed_img=processed_img,
                device=loader.device,
                idx2class=loader.idx2class,
                transform=loader.transform
            )

            # Chuẩn bị kết quả
            result = {
                'success': True,
                'prediction': {
                    'emotion': emotion_label,
                    'confidence': round(confidence, 4),
                    'confidence_percent': round(confidence * 100, 2)
                },
                'all_probabilities': {
                    emotion: round(prob, 4)
                    for emotion, prob in all_probs.items()
                },
                'model_used': model_name,
                'pipeline_used': loader.config['pipeline']
            }

            return jsonify(result)

        except Exception as e:
            return jsonify({
                'success': False,
                'error': f'Lỗi khi xử lý ảnh: {str(e)}'
            }), 500

        finally:
            # Xóa file tạm
            if os.path.exists(filepath):
                os.remove(filepath)

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Lỗi server: {str(e)}'
        }), 500


def calculate_entropy(probabilities):
    """
    Tính entropy của phân phối xác suất (entropy thấp = confident hơn)

    Args:
        probabilities: Dictionary chứa xác suất của các classes

    Returns:
        Entropy value (float)
    """
    import math
    entropy = 0.0
    for prob in probabilities.values():
        if prob > 0:
            entropy -= prob * math.log2(prob)
    return entropy


def compare_models(all_results):
    """
    So sánh các models và xác định model tốt nhất

    Args:
        all_results: List các dict chứa kết quả từ mỗi model
                    Mỗi dict có: model_name, emotion, confidence, all_probabilities

    Returns:
        Dict chứa thông tin model tốt nhất và ranking
    """
    if not all_results:
        return None

    # Tính điểm số cho mỗi model
    model_scores = []

    for result in all_results:
        model_name = result['model_name']
        confidence = result['confidence']
        emotion = result['emotion']
        all_probs = result['all_probabilities']

        # Tính entropy (thấp hơn = tốt hơn)
        entropy = calculate_entropy(all_probs)

        # Đếm số model khác cũng dự đoán cùng emotion (agreement)
        agreement_count = sum(
            1 for r in all_results if r['emotion'] == emotion)

        # Tính điểm tổng hợp:
        # - Confidence cao = tốt (weight: 0.5)
        # - Entropy thấp = tốt (weight: 0.3)
        # - Agreement cao = tốt (weight: 0.2)
        # Normalize entropy (giả sử max entropy ~ log2(7) ≈ 2.8)
        max_entropy = 2.8
        # 0-1, cao hơn = tốt hơn
        normalized_entropy = 1 - (entropy / max_entropy)

        # Normalize agreement (0-1)
        max_agreement = len(all_results)
        normalized_agreement = agreement_count / \
            max_agreement if max_agreement > 0 else 0

        # Tính điểm tổng hợp
        composite_score = (
            0.5 * confidence +  # Confidence quan trọng nhất
            0.3 * normalized_entropy +  # Entropy quan trọng thứ 2
            0.2 * normalized_agreement  # Agreement quan trọng thứ 3
        )

        model_scores.append({
            'model_name': model_name,
            'emotion': emotion,
            'confidence': confidence,
            'confidence_percent': round(confidence * 100, 2),
            'entropy': round(entropy, 4),
            'agreement': agreement_count,
            'composite_score': round(composite_score, 4),
            'all_probabilities': all_probs
        })

    # Sắp xếp theo composite_score (cao nhất = tốt nhất)
    model_scores.sort(key=lambda x: x['composite_score'], reverse=True)

    # Model tốt nhất
    best_model = model_scores[0]

    return {
        'best_model': best_model,
        'ranking': model_scores,
        'total_models': len(all_results)
    }


@app.route('/api/predict_all', methods=['POST'])
def predict_all():
    """
    API nhận ảnh và chạy tất cả models, trả về kết quả từ tất cả models và so sánh

    Request:
        - file: File ảnh (multipart/form-data)

    Returns:
        JSON chứa kết quả từ tất cả models và phân tích so sánh
    """
    try:
        # Kiểm tra có file không
        if 'file' not in request.files:
            return jsonify({
                'success': False,
                'error': 'Không tìm thấy file ảnh'
            }), 400

        file = request.files['file']

        # Kiểm tra file có được chọn không
        if file.filename == '':
            return jsonify({
                'success': False,
                'error': 'Chưa chọn file ảnh'
            }), 400

        # Kiểm tra định dạng file
        if not allowed_file(file.filename):
            return jsonify({
                'success': False,
                'error': f'Định dạng file không được hỗ trợ. Chỉ chấp nhận: {", ".join(app.config["ALLOWED_EXTENSIONS"])}'
            }), 400

        # Kiểm tra nếu là chế độ test (từ trang index)
        test_mode = request.form.get('test_mode', 'false').lower() == 'true'
        if test_mode:
            filename = secure_filename(file.filename)
            if not is_file_in_test_folder(filename):
                return jsonify({
                    'success': False,
                    'error': f'File "{filename}" không tồn tại trong thư mục uploads/test. Vui lòng chọn ảnh từ thư mục test.'
                }), 400

        # Lưu file tạm
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        try:
            from models_core.loader import MODEL_CONFIG

            all_results = []
            errors = []

            # Chạy tất cả models
            for model_name in MODEL_CONFIG.keys():
                try:
                    # Load model
                    loader = get_model_loader(model_name)

                    # Xử lý ảnh qua pipeline (với các bước trung gian cho best_cnn_pipe3, best_efficientnet_b0_tl, best_mobilenetv2_strong_pipe2, best_mobilenetv2_strong_pipe3, best_mobilenetv2_tl, ens_combo_cnn_pipe3_e45, và ens_combo_mobilenetv2_tl_pipe2light_p1_12_p2_38)
                    return_steps = (model_name == 'best_cnn_pipe3' or 
                                   model_name == 'best_efficientnet_b0_tl' or 
                                   model_name == 'best_mobilenetv2_strong_pipe2' or
                                   model_name == 'best_mobilenetv2_strong_pipe3' or
                                   model_name == 'best_mobilenetv2_tl' or
                                   model_name == 'ens_combo_cnn_pipe3_e45' or
                                   model_name == 'ens_combo_mobilenetv2_tl_pipe2light_p1_12_p2_38')
                    preprocess_result = loader.preprocess_image(filepath, return_steps=return_steps)
                    
                    if return_steps and isinstance(preprocess_result, dict):
                        processed_img = preprocess_result['final']
                        pipeline_steps = preprocess_result['steps']
                    else:
                        processed_img = preprocess_result
                        pipeline_steps = None

                    # Dự đoán
                    emotion_label, confidence, all_probs = predict_with_model(
                        model=loader.model,
                        processed_img=processed_img,
                        device=loader.device,
                        idx2class=loader.idx2class,
                        transform=loader.transform
                    )

                    # Chuẩn bị kết quả
                    result = {
                        'model_name': model_name,
                        'emotion': emotion_label,
                        'confidence': round(confidence, 4),
                        'confidence_percent': round(confidence * 100, 2),
                        'all_probabilities': {
                            emotion: round(prob, 4)
                            for emotion, prob in all_probs.items()
                        },
                        'pipeline_used': loader.config['pipeline'],
                        'arch': loader.config['arch']
                    }
                    
                    # Thêm các bước trung gian nếu có (chỉ cho best_cnn_pipe3)
                    if pipeline_steps:
                        result['pipeline_steps'] = {
                            step_name: pil_image_to_base64(step_img)
                            for step_name, step_img in pipeline_steps.items()
                        }
                    
                    all_results.append(result)

                except Exception as e:
                    errors.append({
                        'model_name': model_name,
                        'error': str(e)
                    })
                    print(f"⚠️ Lỗi khi chạy model {model_name}: {str(e)}")

            if not all_results:
                return jsonify({
                    'success': False,
                    'error': 'Không có model nào chạy thành công'
                }), 500

            # So sánh các models
            comparison = compare_models(all_results)

            # Chuẩn bị kết quả
            result = {
                'success': True,
                'all_results': all_results,
                'comparison': comparison,
                'errors': errors if errors else None,
                'total_models': len(MODEL_CONFIG),
                'successful_models': len(all_results)
            }

            return jsonify(result)

        except Exception as e:
            return jsonify({
                'success': False,
                'error': f'Lỗi khi xử lý ảnh: {str(e)}'
            }), 500

        finally:
            # Xóa file tạm
            if os.path.exists(filepath):
                os.remove(filepath)

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Lỗi server: {str(e)}'
        }), 500


@app.route('/api/health', methods=['GET'])
def health_check():
    """API kiểm tra trạng thái server"""
    return jsonify({
        'status': 'healthy',
        'models_cached': len(model_cache),
        'cached_models': list(model_cache.keys())
    })


@app.route('/api/clear_cache', methods=['POST'])
def clear_cache():
    """API xóa cache models (để giải phóng bộ nhớ)"""
    global model_cache
    count = len(model_cache)
    model_cache.clear()

    # Gợi ý Python garbage collector
    import gc
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return jsonify({
        'success': True,
        'message': f'Đã xóa {count} model khỏi cache'
    })


if __name__ == '__main__':
    print("🚀 Khởi động Emotion Recognition Web Application...")
    print(f"📁 Upload folder: {app.config['UPLOAD_FOLDER']}")
    print(f"📦 Models folder: models/")
    print(f"🔧 Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    print("\n" + "="*50)
    print("Các model có sẵn:")
    from models_core.loader import MODEL_CONFIG
    for model_name in MODEL_CONFIG.keys():
        print(f"  - {model_name}")
    print("="*50 + "\n")

    # Chạy app
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 10000)))
