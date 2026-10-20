import os
import cv2
import torch
from model import get_device, FeatureExtractor, LiveVideoRLModel, CHECKPOINT_PATH, CONFIDENCE_THRESHOLD, DEFAULT_SLOT


def run_testing():
    if not os.path.exists(CHECKPOINT_PATH):
        print(f"Error: '{CHECKPOINT_PATH}' not found. Train first.")
        return

    device = get_device()
    print(f"Device: {device}")

    ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    max_cats = ckpt['active_mask'].shape[0]

    extractor = FeatureExtractor(device)
    model = LiveVideoRLModel(max_categories=max_cats).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    active_mask = ckpt['active_mask'].to(device)
    category_list = ckpt['category_list']
    prev_cat_val = torch.tensor([ckpt.get('prev_correct_category', 0.0) / max_cats], device=device)

    cats = [c for c in category_list if c is not None]
    print(f"Loaded {len(cats)} categories: {cats}")
    print("Running... Press Ctrl+C to stop.\n")

    cap = cv2.VideoCapture(0)

    try:
        while True:
            ret, frame = cap.read()
            if not ret: continue

            features = extractor.get_features(frame)

            with torch.no_grad():
                probs = model(features, active_mask, prev_cat_val)
                top_idx = torch.argmax(probs).item()
                top_prob = probs[top_idx].item()
                if top_prob < CONFIDENCE_THRESHOLD:  # nothing known -> default category
                    top_idx = DEFAULT_SLOT
                    top_prob = probs[top_idx].item()

            prev_cat_val = torch.tensor([top_idx / max_cats], device=device)
            print(f"\rPrediction: {category_list[top_idx]:<15} | Confidence: {top_prob*100:>5.1f}%", end="", flush=True)

            # Required on some systems to keep the camera buffer flushing
            cv2.waitKey(1)

    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        cap.release()


if __name__ == "__main__":
    run_testing()
