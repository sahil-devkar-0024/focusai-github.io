"""
FocusAI - AI Attention Tracker
Main Flask application entry point
"""

from flask import Flask, render_template, Response, jsonify, request, send_from_directory
from flask_socketio import SocketIO, emit
import cv2
import base64
import numpy as np
import json
import os
import threading
import time
from datetime import datetime
from detector import AttentionDetector
from session_manager import SessionManager

app = Flask(__name__)
app.config['SECRET_KEY'] = 'focusai-secret-2024'
app.config['UPLOAD_FOLDER'] = os.path.join('static', 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB

socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# Global objects
detector = AttentionDetector()
session_mgr = SessionManager()

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

ALLOWED_EXTENSIONS = {'pdf', 'mp4', 'webm', 'mov', 'avi', 'docx', 'pptx', 'png', 'jpg', 'jpeg', 'gif', 'mp3', 'wav'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# ─── ROUTES ──────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/sessions', methods=['GET'])
def get_sessions():
    return jsonify(session_mgr.get_all_sessions())

@app.route('/api/sessions/start', methods=['POST'])
def start_session():
    data = request.json or {}
    session_id = session_mgr.start_session(data.get('material', 'General Study'))
    return jsonify({'session_id': session_id, 'status': 'started'})

@app.route('/api/sessions/stop', methods=['POST'])
def stop_session():
    data = request.json or {}
    result = session_mgr.stop_session(data.get('session_id'))
    return jsonify(result)

@app.route('/api/sessions/<session_id>', methods=['GET'])
def get_session(session_id):
    return jsonify(session_mgr.get_session(session_id))

@app.route('/api/analytics', methods=['GET'])
def get_analytics():
    return jsonify(session_mgr.get_analytics())

@app.route('/api/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    if file and allowed_file(file.filename):
        from werkzeug.utils import secure_filename
        filename = secure_filename(file.filename)
        # Add timestamp to avoid conflicts
        name, ext = os.path.splitext(filename)
        filename = f"{name}_{int(time.time())}{ext}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        return jsonify({
            'filename': filename,
            'url': f'/static/uploads/{filename}',
            'size': os.path.getsize(filepath),
            'type': ext.lstrip('.').lower()
        })
    return jsonify({'error': 'File type not allowed'}), 400

@app.route('/api/materials', methods=['GET'])
def list_materials():
    """List all uploaded materials"""
    files = []
    folder = app.config['UPLOAD_FOLDER']
    if os.path.exists(folder):
        for f in os.listdir(folder):
            fp = os.path.join(folder, f)
            ext = f.rsplit('.', 1)[-1].lower() if '.' in f else ''
            files.append({
                'filename': f,
                'url': f'/static/uploads/{f}',
                'size': os.path.getsize(fp),
                'type': ext,
                'modified': os.path.getmtime(fp)
            })
    files.sort(key=lambda x: x['modified'], reverse=True)
    return jsonify(files)

@app.route('/api/materials/<filename>', methods=['DELETE'])
def delete_material(filename):
    from werkzeug.utils import secure_filename
    filename = secure_filename(filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    if os.path.exists(filepath):
        os.remove(filepath)
        return jsonify({'status': 'deleted'})
    return jsonify({'error': 'File not found'}), 404

@app.route('/static/uploads/<filename>')
def serve_upload(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

# ─── SOCKET.IO EVENTS ────────────────────────────────────────────────────────

@socketio.on('connect')
def on_connect():
    print(f'Client connected: {request.sid}')
    emit('connected', {'status': 'ok'})

@socketio.on('disconnect')
def on_disconnect():
    print(f'Client disconnected: {request.sid}')

@socketio.on('frame')
def handle_frame(data):
    """Receive a base64 frame from browser, run AI detection, return results"""
    try:
        # Decode base64 image
        img_data = data['image'].split(',')[1] if ',' in data['image'] else data['image']
        img_bytes = base64.b64decode(img_data)
        nparr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if frame is None:
            return

        # Run AI detection
        result = detector.analyze(frame)

        # Update session if active
        session_id = data.get('session_id')
        if session_id:
            session_mgr.record_tick(session_id, result)

        # Send results back
        emit('detection_result', result)

    except Exception as e:
        emit('detection_error', {'error': str(e)})

@socketio.on('start_session')
def ws_start_session(data):
    session_id = session_mgr.start_session(data.get('material', 'General Study'))
    emit('session_started', {'session_id': session_id})

@socketio.on('stop_session')
def ws_stop_session(data):
    result = session_mgr.stop_session(data.get('session_id'))
    emit('session_stopped', result)

# ─── MAIN ────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("=" * 60)
    print("  FocusAI — Attention Tracker")
    print("  Running at: http://127.0.0.1:5000")
    print("=" * 60)
    socketio.run(app, host='0.0.0.0', port=5000, debug=True, allow_unsafe_werkzeug=True)
