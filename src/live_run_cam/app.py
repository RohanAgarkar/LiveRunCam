import cv2
import time
from pathlib import Path

from flask import Flask, Response, jsonify, request
from .model import (
    get_device, FeatureExtractor, LiveLearningAgent, Camera, AppState,
    CHECKPOINT_PATH, MAX_CATEGORIES, DEFAULT_SLOT, DEFAULT_NAME
)

# ──────────────────────── Globals ────────────────────────
device = get_device()
extractor = FeatureExtractor(device)
agent = LiveLearningAgent(device)
camera = Camera()
state = AppState()

loaded = agent.load_model()
if loaded:
    cats = [c for c in agent.category_list[DEFAULT_SLOT + 1:] if c is not None]
    print(f"Loaded checkpoint. Categories: {cats}")
else:
    print("No checkpoint found. Starting fresh.")


# ──────────────────────── Overlay Drawing ────────────────────────
def _text_bg(frame, text, pos, font, scale, color, thickness=2, padding=4):
    x, y = pos
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    cv2.rectangle(frame, (x - padding, y - th - padding),
                  (x + tw + padding, y + baseline + padding), (0, 0, 0), -1)
    cv2.putText(frame, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def draw_overlays(frame):
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    if state.mode == "train":
        bar_col = (50, 30, 30)
        mode_text = "TRAIN MODE"
        mode_col = (100, 180, 255)
    else:
        bar_col = (20, 45, 45)
        mode_text = "EVAL MODE  (C/X to correct)"
        mode_col = (80, 220, 200)
    cv2.rectangle(frame, (0, 0), (w, 38), bar_col, -1)
    cv2.putText(frame, mode_text, (10, 27), font, 0.6, mode_col, 2, cv2.LINE_AA)

    if state.stream_paused:
        cv2.rectangle(frame, (0, 38), (w, 72), (60, 20, 20), -1)
        cv2.putText(frame, "PAUSED", (10, 60), font, 0.6, (0, 0, 255), 2, cv2.LINE_AA)

    y_off = 50

    if state.mode == "train" and state.current_training_category is not None:
        _text_bg(frame, f"Showing: {state.current_training_category}",
                 (10, y_off + 22), font, 0.55, (255, 255, 100), 2)
        y_off += 28

    if state.prediction_ready and state.latest_top1_idx is not None:
        pred_name = state.last_prediction_name
        conf = state.last_confidence * 100

        if state.last_status == "CORRECT":
            pred_col = (0, 255, 0)
        elif state.last_status == "WRONG":
            pred_col = (0, 80, 255)
        elif state.mode == "train" and state.current_training_idx is not None:
            pred_col = (0, 220, 0) if state.latest_top1_idx == state.current_training_idx else (0, 100, 255)
        else:
            pred_col = (255, 255, 255)

        _text_bg(frame, f"Pred: {pred_name} ({conf:.1f}%)",
                 (10, y_off + 22), font, 0.6, pred_col, 2)
        y_off += 28

        if state.last_status:
            s_col = (0, 255, 0) if state.last_status == "CORRECT" else (0, 80, 255)
            _text_bg(frame, state.last_status, (10, y_off + 22), font, 0.6, s_col, 2)

    num_cats = sum(x is not None for x in agent.category_list[DEFAULT_SLOT + 1:])
    stats = f"Cats: {num_cats}/{MAX_CATEGORIES - 1}  |  Frame: {state.frame_count}  |  c:{agent.c}  w:{agent.w}"
    cv2.rectangle(frame, (0, h - 28), (w, h), (30, 30, 30), -1)
    cv2.putText(frame, stats, (10, h - 8), font, 0.45, (160, 160, 160), 1, cv2.LINE_AA)
    if state.last_online_loss is not None:
        loss_txt = f"Loss: {state.last_online_loss:.4f}"
        (tw, _), _ = cv2.getTextSize(loss_txt, font, 0.45, 1)
        cv2.putText(frame, loss_txt, (w - tw - 10, h - 8), font, 0.45, (160, 160, 160), 1, cv2.LINE_AA)

    return frame


# ──────────────────────── MJPEG Stream ────────────────────────
def generate_frames():
    try:
        while True:
            if state.stream_paused:
                with state.lock:
                    if state.latest_frame is not None:
                        display = draw_overlays(state.latest_frame.copy())
                if state.latest_frame is not None:
                    _, buf = cv2.imencode('.jpg', display, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
                time.sleep(0.033)
                continue

            ret, frame = camera.read()
            if not ret:
                time.sleep(0.01)
                continue

            features = extractor.get_features(frame)

            with state.lock:
                state.latest_frame = frame.copy()
                state.frame_count += 1
                state.last_status = ""
                state.prediction_ready = False

                num_active = agent.active_mask.sum().item()

                if num_active == 0:
                    state.latest_top1_idx = None
                    state.last_prediction_name = "N/A"
                    state.last_confidence = 0.0
                else:
                    top1_idx, log_prob, prob, entropy = agent.process_frame(features)
                    if top1_idx is not None:
                        state.latest_top1_idx = top1_idx
                        state.latest_log_prob = log_prob
                        state.latest_prob = prob
                        state.latest_entropy = entropy
                        state.latest_features = features
                        state.last_prediction_name = agent.category_list[top1_idx]
                        state.last_confidence = prob.item()  # <-- FIX: convert tensor to float
                        state.prediction_ready = True

                display = draw_overlays(frame.copy())

            _, buf = cv2.imencode('.jpg', display, [cv2.IMWRITE_JPEG_QUALITY, 80])
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
    except GeneratorExit:
        pass


# ──────────────────────── Flask App ────────────────────────
app = Flask(__name__)


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/api/status')
def get_status():
    with state.lock:
        cats = [c for c in agent.category_list[DEFAULT_SLOT + 1:] if c is not None]
        buf_counts = agent.replay_buffer.counts()
        toast = state.toast_message if (time.time() - state.toast_time) < 3.0 else ""
        return jsonify({
            'mode': state.mode,
            'stream_paused': state.stream_paused,
            'current_training_category': state.current_training_category,
            'categories': cats,
            'num_categories': len(cats),
            'prediction_ready': state.prediction_ready,
            'last_prediction': state.last_prediction_name,
            'last_confidence': round(float(state.last_confidence) * 100, 1),  # <-- FIX: defensive cast
            'last_status': state.last_status,
            'last_online_loss': round(state.last_online_loss, 4) if state.last_online_loss is not None else None,
            'last_replay_loss': round(state.last_replay_loss, 4) if state.last_replay_loss is not None else None,
            'frame_count': state.frame_count,
            'total_correct': state.total_correct,
            'total_incorrect': state.total_incorrect,
            'c': agent.c, 'w': agent.w,
            'buffer_counts': buf_counts,
            'buffer_total': len(agent.replay_buffer),
            'toast': toast,
        })


@app.route('/api/mode', methods=['POST'])
def set_mode():
    data = request.get_json(silent=True) or {}
    new_mode = data.get('mode')
    if new_mode not in ('train', 'eval'):
        return jsonify({'error': 'Invalid mode'}), 400
    with state.lock:
        state.mode = new_mode
        if new_mode == "eval":
            state.current_training_category = None
            state.current_training_idx = None
        state.prediction_ready = False
        state.last_status = ""
        state.toast_message = f"Switched to {new_mode.upper()} mode"
        state.toast_time = time.time()
    return jsonify({'success': True, 'mode': new_mode})


@app.route('/api/category/start', methods=['POST'])
def start_training_category():
    data = request.get_json(silent=True) or {}
    name = (data.get('category_name') or '').strip()
    if not name:
        return jsonify({'error': 'Category name required'}), 400
    with state.lock:
        if state.mode != "train":
            return jsonify({'error': 'Must be in train mode'}), 400
        if name.lower() == DEFAULT_NAME.lower():
            return jsonify({'error': f'"{DEFAULT_NAME}" is reserved'}), 400
        is_new = name not in agent.category_list
        if is_new:
            idx = agent.add_new_category(name)
            if idx is None:
                return jsonify({'error': f'Max categories ({MAX_CATEGORIES - 1}) reached'}), 400
            state.current_training_idx = idx
            state.toast_message = f"New category '{name}' added (slot {idx})"
        else:
            state.current_training_idx = agent.category_list.index(name)
            state.toast_message = f"Training '{name}'"
        state.current_training_category = name
        state.prediction_ready = False
        state.last_status = ""
        state.toast_time = time.time()
    return jsonify({'success': True, 'category': name, 'is_new': is_new})


@app.route('/api/category/stop', methods=['POST'])
def stop_training_category():
    with state.lock:
        state.current_training_category = None
        state.current_training_idx = None
        state.prediction_ready = False
        state.last_status = ""
        state.toast_message = "Training stopped"
        state.toast_time = time.time()
    return jsonify({'success': True})


@app.route('/api/feedback', methods=['POST'])
def give_feedback():
    data = request.get_json(silent=True) or {}
    is_correct = data.get('correct')
    with state.lock:
        if not state.prediction_ready or state.latest_top1_idx is None:
            return jsonify({'error': 'No prediction ready'}), 400
        if state.latest_log_prob is None:
            return jsonify({'error': 'Missing log_prob'}), 400

        if agent.is_duplicate(state.latest_features):
            return jsonify({'error': 'Same scene as last label, feedback skipped'}), 409

        agent.last_feature = state.latest_features.detach()
        num_cats = sum(x is not None for x in agent.category_list)
        top1_idx = state.latest_top1_idx

        if is_correct:
            loss_val, rewarded = agent.apply_feedback(
                True, state.latest_log_prob, state.latest_prob, num_cats, entropy=state.latest_entropy
            )
            state.last_status = "CORRECT"
            state.total_correct += 1
            agent.store_experience(state.latest_features, top1_idx)
            agent.prev_correct_category = float(top1_idx)
            streak = agent.c % agent.reward_streak
            if rewarded:
                state.toast_message = f"Reward! {agent.c} correct in a row"
            else:
                state.toast_message = f"Streak {streak}/{agent.reward_streak} (no reward yet)"
            state.toast_time = time.time()
        else:
            loss_val, _ = agent.apply_feedback(
                False, state.latest_log_prob, state.latest_prob, num_cats, entropy=state.latest_entropy
            )
            state.last_status = "WRONG"
            state.total_incorrect += 1
            if state.current_training_idx is not None:
                agent.store_experience(state.latest_features, state.current_training_idx)
            state.toast_message = f"Penalty. Streak reset (need {agent.reward_streak} C in a row)"
            state.toast_time = time.time()

        if loss_val is not None:
            state.last_online_loss = loss_val

        state.replay_counter += 1
        if state.replay_counter % agent.replay_every == 0 and len(agent.replay_buffer) >= 2:
            rl = agent.replay_step()
            if rl is not None:
                state.last_replay_loss = rl

        state.prediction_ready = False
        state.latest_log_prob = None
        state.latest_entropy = None

    return jsonify({
        'success': True,
        'loss': round(loss_val, 4) if loss_val is not None else None,
        'status': state.last_status,
        'streak': agent.c,
        'rewarded': bool(is_correct and loss_val is not None),
    })


@app.route('/api/stream/pause', methods=['POST'])
def pause_stream():
    with state.lock:
        state.stream_paused = True
    return jsonify({'success': True})


@app.route('/api/stream/resume', methods=['POST'])
def resume_stream():
    with state.lock:
        state.stream_paused = False
    return jsonify({'success': True})


@app.route('/api/save', methods=['POST'])
def save_model():
    agent.save_model()
    with state.lock:
        state.toast_message = "Model saved!"
        state.toast_time = time.time()
    return jsonify({'success': True})


@app.route('/api/category/delete', methods=['POST'])
def delete_category():
    data = request.get_json(silent=True) or {}
    name = (data.get('category_name') or '').strip()
    if name == DEFAULT_NAME:
        return jsonify({'error': f'"{DEFAULT_NAME}" cannot be deleted'}), 400
    with state.lock:
        if name in agent.category_list[DEFAULT_SLOT + 1:]:
            idx = agent.category_list.index(name)
            agent.category_list[idx] = None
            agent.active_mask[idx] = False
            agent.replay_buffer.remove_category(idx)
            if state.current_training_idx == idx:
                state.current_training_category = None
                state.current_training_idx = None
                state.prediction_ready = False
                state.last_status = ""
            state.toast_message = f"Deleted '{name}'"
            state.toast_time = time.time()
            return jsonify({'success': True})
        return jsonify({'error': f'"{name}" not found'}), 404


@app.route('/')
def index():
    template = Path(__file__).parent / 'templates' / 'index.html'
    with open(template, 'r', encoding='utf-8') as f:
        return Response(f.read(), mimetype='text/html')


if __name__ == '__main__':
    print(f"Device: {device}")
    cats = [c for c in agent.category_list[DEFAULT_SLOT + 1:] if c is not None]
    print(f"Categories: {cats if cats else 'None'}")
    print("Open http://localhost:5001 in your browser")
    print("Shortcuts: 1=Train  2=Eval  Space=Pause  C=Correct  X=Incorrect  S=Save")
    try:
        app.run(host='0.0.0.0', port=5001, debug=False, threaded=True)
    finally:
        camera.release()