"""Flask application factory."""

from flask import Flask, jsonify
from flask_cors import CORS

from .config import CORS_ORIGINS, MAX_IMAGE_BYTES


def create_app():
    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = MAX_IMAGE_BYTES + 256 * 1024
    CORS(app, resources={r'/api/*': {'origins': CORS_ORIGINS}})

    from .api import api
    app.register_blueprint(api)

    @app.errorhandler(413)
    def request_too_large(_error):
        return jsonify(error='file_too_large', message='Ảnh vượt quá giới hạn 10 MB.'), 413

    return app
