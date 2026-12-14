"""HTTP routes for image recognition."""

import cv2
import numpy as np
from flask import Blueprint, jsonify, request

from .config import MAX_IMAGE_BYTES
from . import recognition


api = Blueprint('api', __name__, url_prefix='/api')


@api.post('/predict')
def predict_label():
    file = request.files.get('file')
    if file is None or not file.filename:
        return jsonify(error='missing_file', message='Vui lòng tải lên ảnh ở trường file.'), 400
    if file.mimetype not in {'image/jpeg', 'image/png', 'image/webp'}:
        return jsonify(error='unsupported_type', message='Chỉ hỗ trợ ảnh JPEG, PNG hoặc WebP.'), 400

    raw_image = file.read(MAX_IMAGE_BYTES + 1)
    if len(raw_image) > MAX_IMAGE_BYTES:
        return jsonify(error='file_too_large', message='Ảnh vượt quá giới hạn 10 MB.'), 413
    if not raw_image:
        return jsonify(error='invalid_image', message='File ảnh trống hoặc không hợp lệ.'), 400
    image = cv2.imdecode(np.frombuffer(raw_image, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return jsonify(error='invalid_image', message='Không thể đọc file ảnh.'), 400
    return jsonify(recognition.recognize(image))


@api.get('/health')
def health():
    return jsonify(status='ok')
