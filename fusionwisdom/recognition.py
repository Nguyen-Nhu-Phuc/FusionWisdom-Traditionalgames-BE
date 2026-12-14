"""Load the detector and match detected features to folk games."""

import base64

import cv2
import pandas as pd
from ultralytics import RTDETR

from .config import ASSETS_DIR, MAX_JACCARD_DISTANCE


model = RTDETR(str(ASSETS_DIR / 'best.pt'))
features_col = pd.read_excel(ASSETS_DIR / 'rules.xlsx').iloc[:, -1].dropna().tolist()
features_list = [set(item.split(', ')) for item in features_col]
classes_txt = (ASSETS_DIR / 'classes.txt').read_text(encoding='utf-8').splitlines()
games = (ASSETS_DIR / 'games.txt').read_text(encoding='utf-8').splitlines()

if len(features_list) != len(games):
    raise ValueError('The number of rules must match the number of games')
if [model.names[i] for i in range(len(model.names))] != classes_txt:
    raise ValueError('classes.txt must match the model class names and order')
if not all(rule <= set(classes_txt) for rule in features_list):
    raise ValueError('Every rule feature must exist in classes.txt')


def detect_features(detector, image):
    results = detector(image, conf=0.3, save=False)
    return results[0].boxes.cls.tolist(), results[0].boxes.xyxy.tolist()


def jaccard_distance(first, second):
    intersection = len(first.intersection(second))
    union = len(first.union(second))
    return 1 - intersection / union if union else 1


def match_game(labels):
    if not labels:
        return None, None, 1.0
    distances = [jaccard_distance(labels, rule) for rule in features_list]
    index = min(range(len(distances)), key=distances.__getitem__)
    distance = distances[index]
    if distance > MAX_JACCARD_DISTANCE:
        return None, None, distance
    return games[index], index, distance


def crop_detected_images(image, boxes):
    images = []
    for box in boxes:
        x1, y1, x2, y2 = map(int, box)
        cropped = image[y1:y2, x1:x2]
        if cropped.size == 0:
            continue
        success, encoded = cv2.imencode('.jpg', cropped)
        if success:
            images.append(base64.b64encode(encoded).decode('utf-8'))
    return images


def recognize(image):
    class_indices, boxes = detect_features(model, image)
    indices = [int(index) for index in class_indices]
    labels = {classes_txt[index] for index in indices}
    game, rule_index, distance = match_game(labels)

    return {
        'detected_cls': sorted(labels),
        'detections': [
            {'label': classes_txt[index], 'bbox': [float(value) for value in box]}
            for index, box in zip(indices, boxes)
        ],
        'image_size': {'width': image.shape[1], 'height': image.shape[0]},
        'min_index_jaccard': rule_index,
        'predicted_label': game,
        'detected_images': crop_detected_images(image, boxes),
        'match_distance': distance,
    }
