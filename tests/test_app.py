import io
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import app as backend
from fusionwisdom import recognition


class PredictApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = backend.app.test_client()
        success, encoded = cv2.imencode('.jpg', np.zeros((8, 8, 3), dtype=np.uint8))
        assert success
        cls.image = encoded.tobytes()

    def post_image(self, content=None, filename='image.jpg', mimetype='image/jpeg'):
        return self.client.post('/api/predict', data={
            'file': (io.BytesIO(self.image if content is None else content), filename, mimetype)
        })

    def test_missing_file(self):
        response = self.client.post('/api/predict')
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json['error'], 'missing_file')

    def test_invalid_type_and_image(self):
        self.assertEqual(self.post_image(mimetype='text/plain').json['error'], 'unsupported_type')
        response = self.post_image(content=b'not an image')
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json['error'], 'invalid_image')

    def test_large_file(self):
        response = self.post_image(content=b'x' * (10 * 1024 * 1024 + 1))
        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.json['error'], 'file_too_large')

    @patch.object(recognition, 'detect_features', return_value=([], []))
    def test_no_detections_return_unknown(self, _detect):
        response = self.post_image()
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.json['predicted_label'])
        self.assertIsNone(response.json['min_index_jaccard'])
        self.assertEqual(response.json['detected_cls'], [])

    @patch.object(recognition, 'detect_features', return_value=([1.0, 5.0], []))
    def test_blindfolded_duck_maps_to_correct_game(self, _detect):
        response = self.post_image()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json['predicted_label'], 'Blindfolded duck catching')
        self.assertEqual(response.json['min_index_jaccard'], 2)
        self.assertEqual(response.json['match_distance'], 0)

    @patch.object(recognition, 'detect_features', return_value=(
        [1.0, 1.0, 5.0], [[1, 2, 4, 6], [4, 1, 7, 5], [0, 0, 2, 2]]
    ))
    def test_boxes_keep_each_detected_instance(self, _detect):
        response = self.post_image()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json['image_size'], {'width': 8, 'height': 8})
        self.assertEqual(response.json['detected_cls'], ['blindfolded', 'duck'])
        self.assertEqual(response.json['detections'], [
            {'label': 'blindfolded', 'bbox': [1, 2, 4, 6]},
            {'label': 'blindfolded', 'bbox': [4, 1, 7, 5]},
            {'label': 'duck', 'bbox': [0, 0, 2, 2]},
        ])

    def test_weak_match_is_unknown(self):
        with patch.object(recognition, 'MAX_JACCARD_DISTANCE', 0.4):
            self.assertEqual(recognition.match_game({'blindfolded'})[:2], (None, None))

    def test_health_and_cors(self):
        self.assertEqual(self.client.get('/api/health').json['status'], 'ok')
        response = self.client.get('/api/health', headers={'Origin': 'http://localhost:5173'})
        self.assertEqual(response.headers['Access-Control-Allow-Origin'], 'http://localhost:5173')
        response = self.client.get('/api/health', headers={'Origin': 'https://example.com'})
        self.assertNotIn('Access-Control-Allow-Origin', response.headers)


if __name__ == '__main__':
    unittest.main()
