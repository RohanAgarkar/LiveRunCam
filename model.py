import cv2
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical
import torchvision.models as models
import torchvision.transforms as transforms
import os
import csv
import random
from collections import deque
import threading

CHECKPOINT_PATH = "rl_checkpoint.pth"
LOSS_LOG_PATH = "loss_log.csv"
MAX_CATEGORIES = 15


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class FeatureExtractor:
    def __init__(self, device):
        self.device = device
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-1])
        self.feature_extractor.eval().to(self.device)
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def get_features(self, frame):
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        input_tensor = self.transform(frame_rgb).unsqueeze(0).to(self.device)
        with torch.no_grad():
            features = self.feature_extractor(input_tensor)
        return features.squeeze()


class LiveVideoRLModel(nn.Module):
    def __init__(self, input_dim=256, hidden_dim=256, max_categories=MAX_CATEGORIES):
        super().__init__()
        self.adapter = nn.Linear(512, input_dim)
        self.fc1 = nn.Linear(input_dim + 1, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.classifier_head = nn.Linear(hidden_dim, max_categories)

    def forward(self, frame_features, active_mask, prev_cat_val):
        x = F.relu(self.adapter(frame_features))
        x = torch.cat((x, prev_cat_val), dim=0)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        logits = self.classifier_head(x)
        masked_logits = logits.masked_fill(~active_mask, float('-inf'))
        return F.softmax(masked_logits, dim=-1)

    def forward_batch(self, frame_features, active_mask, prev_cat_val):
        x = F.relu(self.adapter(frame_features))
        x = torch.cat((x, prev_cat_val), dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        logits = self.classifier_head(x)
        masked_logits = logits.masked_fill(~active_mask.unsqueeze(0), float('-inf'))
        return masked_logits


class ReplayBuffer:
    def __init__(self, max_categories, capacity_per_category=200):
        self.max_categories = max_categories
        self.capacity_per_category = capacity_per_category
        self.buffers = [deque(maxlen=capacity_per_category) for _ in range(max_categories)]

    def add(self, features, target_idx, prev_cat_val, priority=1.0):
        self.buffers[target_idx].append({
            'features': features.detach().cpu(),
            'target_idx': target_idx,
            'prev_cat_val': float(prev_cat_val),
            'priority': float(priority),
        })

    def sample_balanced(self, batch_size, active_indices, use_priority=True):
        available = [i for i in active_indices if len(self.buffers[i]) > 0]
        if not available:
            return []
        per_cat = max(1, batch_size // len(available))
        samples = []
        for idx in available:
            buf = list(self.buffers[idx])
            k = min(per_cat, len(buf))
            if use_priority and len(buf) > k:
                weights = [max(item['priority'], 1e-3) for item in buf]
                chosen = random.choices(buf, weights=weights, k=k)
            else:
                chosen = random.sample(buf, k)
            samples.extend(chosen)
        random.shuffle(samples)
        return samples[:batch_size]

    def __len__(self):
        return sum(len(b) for b in self.buffers)

    def counts(self):
        return {i: len(b) for i, b in enumerate(self.buffers) if len(b) > 0}


class LiveLearningAgent:
    def __init__(self, device, max_categories=MAX_CATEGORIES, delta=0.01, beta=0.02,
                 lambda_=0.5, eta=0.01, lr=1e-4, replay_capacity_per_cat=200,
                 replay_batch_size=32, replay_every=5):
        self.device = device
        self.model = LiveVideoRLModel(max_categories=max_categories).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.delta, self.beta, self.lambda_, self.eta = delta, beta, lambda_, eta
        self.max_categories = max_categories
        self.category_list = [None] * max_categories
        self.active_mask = torch.zeros(max_categories, dtype=torch.bool).to(self.device)
        self.c, self.w = 0, 0
        self.loss_history = []
        self.replay_loss_history = []
        self.entropy_history = []
        self.prev_correct_category = 0.0
        self.replay_buffer = ReplayBuffer(max_categories, capacity_per_category=replay_capacity_per_cat)
        self.replay_batch_size = replay_batch_size
        self.replay_every = replay_every

    def add_new_category(self, category_name):
        for i in range(self.max_categories):
            if self.category_list[i] is None:
                self.category_list[i] = category_name
                self.active_mask[i] = True
                return i
        return None

    def process_frame(self, frame_features):
        mask = self.active_mask.to(frame_features.device)
        prev_cat_tensor = torch.tensor(
            [self.prev_correct_category / self.max_categories], device=self.device
        )
        if self.active_mask.sum() == 0:
            return None, None, None, None
        probs = self.model(frame_features, mask, prev_cat_tensor)
        dist = Categorical(probs)
        top1_idx = torch.argmax(probs)
        entropy = dist.entropy()
        return top1_idx.item(), dist.log_prob(top1_idx), probs.squeeze(0)[top1_idx.item()], entropy

    def _calc_loss(self, log_prob, prob, c, w, rb, is_reward, entropy=None):
        rate = self.delta if is_reward else self.beta
        successive_val = c if is_reward else w
        scaling = 2.0 * (1.0 - torch.exp(
            -torch.tensor(float(rate * successive_val * rb), device=self.device)
        ))
        weight = scaling + (self.lambda_ * (1.0 - torch.tensor(float(prob), device=self.device)))
        loss = -(weight * log_prob) if is_reward else (weight * log_prob)

        # Entropy regularization (paper eq. 6): L(θ) = -Wt*log πθ - η*H(πθ)
        # Preserves gradient flow when the policy saturates toward determinism,
        # preventing the model from becoming blind to penalties on new categories.
        if entropy is not None:
            loss = loss - self.eta * entropy

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def apply_reward(self, log_prob, prob, num_cats, entropy=None):
        self.c += 1
        self.w = 0
        v = self._calc_loss(log_prob, prob, self.c, self.w, float(num_cats), True, entropy=entropy)
        self.loss_history.append(v)
        if entropy is not None:
            self.entropy_history.append(entropy.item())
        return v

    def apply_penalty(self, log_prob, prob, num_cats, entropy=None):
        self.w += 1
        self.c = 0
        v = self._calc_loss(log_prob, prob, self.c, self.w, float(num_cats), False, entropy=entropy)
        self.loss_history.append(v)
        if entropy is not None:
            self.entropy_history.append(entropy.item())
        return v

    def store_experience(self, features, target_idx, was_correct):
        priority = 2.0 if not was_correct else 0.5
        self.replay_buffer.add(features, target_idx, self.prev_correct_category, priority=priority)

    def replay_step(self):
        active_indices = [i for i in range(self.max_categories) if self.active_mask[i]]
        batch = self.replay_buffer.sample_balanced(self.replay_batch_size, active_indices)
        if len(batch) < 2:
            return None
        feats = torch.stack([b['features'] for b in batch]).to(self.device)
        targets = torch.tensor([b['target_idx'] for b in batch], dtype=torch.long, device=self.device)
        prev_cats = torch.tensor(
            [[b['prev_cat_val'] / self.max_categories] for b in batch],
            dtype=torch.float32, device=self.device
        )
        logits = self.model.forward_batch(feats, self.active_mask.to(self.device), prev_cats)
        loss = F.cross_entropy(logits, targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        v = loss.item()
        self.replay_loss_history.append(v)
        return v

    def save_model(self):
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'category_list': self.category_list,
            'active_mask': self.active_mask.cpu(),
            'c': self.c, 'w': self.w,
            'prev_correct_category': self.prev_correct_category
        }, CHECKPOINT_PATH)
        with open(LOSS_LOG_PATH, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Step', 'OnlineLoss', 'ReplayLoss'])
            for i in range(max(len(self.loss_history), len(self.replay_loss_history))):
                row = [i]
                row.append(self.loss_history[i] if i < len(self.loss_history) else '')
                row.append(self.replay_loss_history[i] if i < len(self.replay_loss_history) else '')
                writer.writerow(row)

    def load_model(self):
        if not os.path.exists(CHECKPOINT_PATH):
            return False
        try:
            ckpt = torch.load(CHECKPOINT_PATH, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt['model_state_dict'])
            self.optimizer.load_state_dict(ckpt['optimizer_state_dict'])
            self.category_list = ckpt['category_list']
            self.active_mask = ckpt['active_mask'].to(self.device)
            self.c = ckpt['c']
            self.w = ckpt['w']
            self.prev_correct_category = ckpt['prev_correct_category']
            return True
        except Exception as e:
            print(f"Failed to load checkpoint: {e}")
            return False


class Camera:
    def __init__(self, src=0, width=640, height=480):
        self.src = src
        self.width = width
        self.height = height
        self.cap = None
        self.lock = threading.Lock()

    def read(self):
        with self.lock:
            if self.cap is None:
                self.cap = cv2.VideoCapture(self.src)
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            if self.cap and self.cap.isOpened():
                return self.cap.read()
            return False, None

    def release(self):
        with self.lock:
            if self.cap:
                self.cap.release()
                self.cap = None


class AppState:
    def __init__(self):
        self.lock = threading.Lock()
        self.mode = "eval"
        self.stream_paused = False
        self.current_training_category = None
        self.current_training_idx = None
        self.latest_top1_idx = None
        self.latest_log_prob = None
        self.latest_prob = None
        self.latest_entropy = None
        self.latest_features = None
        self.prediction_ready = False
        self.frame_count = 0
        self.total_correct = 0
        self.total_incorrect = 0
        self.last_online_loss = None
        self.last_replay_loss = None
        self.last_status = ""
        self.last_prediction_name = ""
        self.last_confidence = 0.0
        self.latest_frame = None
        self.replay_counter = 0
        self.toast_message = ""
        self.toast_time = 0
