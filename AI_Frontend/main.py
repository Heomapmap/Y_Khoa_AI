from flask import Flask
from dashboard.views import dashboard_bp
from train.views import train_bp
from archive.views import archive_bp
import os

app = Flask(__name__)
app.secret_key = 'dev-secret-key'

app.register_blueprint(dashboard_bp, url_prefix='/')
app.register_blueprint(train_bp, url_prefix='/train')
app.register_blueprint(archive_bp, url_prefix='/archive')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DATA = os.path.join(BASE_DIR, '..', 'AI_Backend', 'data')

@app.route('/data/<path:subpath>')
def serve_data(subpath):
    from flask import send_from_directory
    return send_from_directory(BACKEND_DATA, subpath)

if __name__ == '__main__':
    app.run(debug=True, port=5001)