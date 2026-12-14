"""Evaluate game recognition using a labeled CSV: image_path,expected_game."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2

from fusionwisdom.recognition import classes_txt, detect_features, games, match_game, model


def evaluate(manifest_path):
    manifest_path = Path(manifest_path).resolve()
    counts = Counter()
    by_game = defaultdict(Counter)
    with manifest_path.open(newline='', encoding='utf-8-sig') as manifest:
        reader = csv.DictReader(manifest)
        if not {'image_path', 'expected_game'} <= set(reader.fieldnames or []):
            raise ValueError('CSV must contain image_path and expected_game columns')
        for row_number, row in enumerate(reader, start=2):
            expected = row['expected_game'].strip()
            if expected not in games:
                raise ValueError(f'Unknown expected_game on CSV line {row_number}: {expected}')
            image_path = manifest_path.parent / row['image_path'].strip()
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f'Cannot read image on CSV line {row_number}: {image_path}')
            class_indices, _boxes = detect_features(model, image)
            labels = {classes_txt[int(index)] for index in class_indices}
            predicted, _index, _distance = match_game(labels)
            counts['total'] += 1
            counts['correct'] += predicted == expected
            by_game[expected]['total'] += 1
            by_game[expected]['correct'] += predicted == expected
            if predicted is None:
                counts['unknown'] += 1
    if not counts['total']:
        raise ValueError('CSV contains no labeled images')
    return {
        'total': counts['total'],
        'correct': counts['correct'],
        'accuracy': counts['correct'] / counts['total'],
        'unknown': counts['unknown'],
        'per_game': {
            game: {
                'total': values['total'],
                'correct': values['correct'],
                'recall': values['correct'] / values['total'],
            }
            for game, values in by_game.items()
        },
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', help='CSV file with image_path and expected_game columns')
    args = parser.parse_args()
    print(json.dumps(evaluate(args.manifest), ensure_ascii=False, indent=2))
