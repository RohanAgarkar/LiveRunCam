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
MAX_CATEGORIES = 15            # total output slots, including the reserved default slot
DEFAULT_SLOT = 0               # reserved 'nothing known' category, never trained/deleted
DEFAULT_NAME = "Unknown"
CONFIDENCE_THRESHOLD = 0.6     # top-1 prob below this -> predict DEFAULT_SLOT
FORMAT_VERSION = 2             # v1 = no reserved slot (old checkpoints)
DUPLICATE_SIM_THRESHOLD = 0.97 # cosine similarity above which a frame repeats the last labelled one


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


class SumTree:
    """Binary tree where each internal node stores the sum of its children.
    Leaves hold per-transition priorities, giving O(log n) sampling and updates."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = [0.0] * (2 * capacity - 1)
        self.data = [None] * capacity
        self.write = 0
        self.n_entries = 0

    def total(self):
        return self.tree[0]

    def _set_leaf(self, leaf_pos, priority):
        tree_idx = leaf_pos + self.capacity - 1
        change = priority - self.tree[tree_idx]
        self.tree[tree_idx] = priority
        while tree_idx != 0:
            tree_idx = (tree_idx - 1) // 2
            self.tree[tree_idx] += change

    def add(self, priority, data):
        pos = self.write
        self.data[pos] = data
        self._set_leaf(pos, priority)
        self.write = (self.write + 1) % self.capacity
        self.n_entries = min(self.n_entries + 1, self.capacity)
        return pos

    def update(self, leaf_pos, priority):
        self._set_leaf(leaf_pos, priority)

    def get(self, s):
        """Return (leaf_pos, priority, data) for the leaf whose cumulative range contains s."""
        idx = 0
        while True:
            left = 2 * idx + 1
            if left >= len(self.tree):
                break
            if s <= self.tree[left]:
                idx = left
            else:
                s -= self.tree[left]
                idx = left + 1
        leaf_pos = idx - (self.capacity - 1)
        return leaf_pos, self.tree[idx], self.data[leaf_pos]


class PrioritizedReplayBuffer:
    """Prioritized Experience Replay (Schaul et al., 2016).

    - Priority p_i = (|TD error| + eps)^alpha, where the per-sample cross-entropy
      loss is used as the error signal (the replay objective is supervised).
    - Sampling probability P(i) = p_i / sum_k p_k (stratified over the batch).
    - Importance-sampling weights w_i = (N * P(i))^-beta / max_j w_j correct the bias
      introduced by non-uniform sampling; beta is annealed from beta_start to 1.
    - New transitions enter at the current max priority so they are sampled soon.
    """

    def __init__(self, capacity=3000, alpha=0.6, beta_start=0.4, beta_steps=2000, eps=1e-5):
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_steps = beta_steps
        self.eps = eps
        self.tree = SumTree(capacity)
        self.max_priority = 1.0
        self.sample_count = 0

    @property
    def beta(self):
        frac = min(1.0, self.sample_count / self.beta_steps)
        return self.beta_start + frac * (1.0 - self.beta_start)

    def add(self, features, target_idx, prev_cat_val):
        data = {
            'features': features.detach().cpu(),
            'target_idx': target_idx,
            'prev_cat_val': float(prev_cat_val),
        }
        self.tree.add(self.max_priority ** self.alpha, data)

    def sample(self, batch_size):
        """Returns (samples, leaf_positions, is_weights). Empty lists if nothing is sampleable."""
        total = self.tree.total()
        if self.tree.n_entries == 0 or total <= 0:
            return [], [], []

        self.sample_count += 1
        segment = total / batch_size
        samples, positions, probs = [], [], []
        for i in range(batch_size):
            s = random.uniform(i * segment, (i + 1) * segment)
            pos, p, data = self.tree.get(s)
            if data is None or p <= 0:  # guard against float edge cases / removed categories
                continue
            samples.append(data)
            positions.append(pos)
            probs.append(p / total)

        if not samples:
            return [], [], []

        n = self.tree.n_entries
        weights = [(n * P) ** (-self.beta) for P in probs]
        max_w = max(weights)
        weights = [w / max_w for w in weights]  # normalize so the largest weight is 1
        return samples, positions, weights

    def update_priorities(self, positions, losses):
        for pos, loss in zip(positions, losses):
            p = abs(loss) + self.eps
            self.max_priority = max(self.max_priority, p)
            self.tree.update(pos, p ** self.alpha)

    def remove_category(self, idx):
        """Zero the priority of every transition belonging to a deleted category."""
        for pos in range(self.tree.n_entries):
            d = self.tree.data[pos]
            if d is not None and d['target_idx'] == idx:
                self.tree.update(pos, 0.0)

    def __len__(self):
        return self.tree.n_entries

    def counts(self):
        out = {}
        for pos in range(self.tree.n_entries):
            d = self.tree.data[pos]
            if d is not None and self.tree.tree[pos + self.tree.capacity - 1] > 0:
                out[d['target_idx']] = out.get(d['target_idx'], 0) + 1
        return out


class LiveLearningAgent:
    def __init__(self, device, max_categories=MAX_CATEGORIES, delta=0.01, beta=0.02,
                 lambda_=0.5, eta=0.01, lr=1e-4, replay_capacity=3000,
                 replay_batch_size=32, replay_every=5, reward_streak=5):
        self.device = device
        self.model = LiveVideoRLModel(max_categories=max_categories).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.delta, self.beta, self.lambda_, self.eta = delta, beta, lambda_, eta
        self.max_categories = max_categories
        self.category_list = [None] * max_categories
        self.category_list[DEFAULT_SLOT] = DEFAULT_NAME
        self.active_mask = torch.zeros(max_categories, dtype=torch.bool).to(self.device)
        self.active_mask[DEFAULT_SLOT] = True
        self.c, self.w = 0, 0
        self.loss_history = []
        self.replay_loss_history = []
        self.entropy_history = []
        self.prev_correct_category = 0.0
        self.replay_buffer = PrioritizedReplayBuffer(capacity=replay_capacity)
        self.replay_batch_size = replay_batch_size
        self.replay_every = replay_every
        # Sparse reward: positive reward only at every `reward_streak` consecutive correct
        # answers (5, 10, 15, ...). Every wrong answer gets a penalty and resets the streak.
        self.reward_streak = reward_streak
        # Features of the last frame that received feedback, used to skip repeated frames
        self.last_feature = None

    def is_duplicate(self, features):
        # Feedback on a frame nearly identical to the last labelled one adds no new information
        if self.last_feature is None:
            return False
        sim = F.cosine_similarity(features.flatten(), self.last_feature.flatten(), dim=0)
        return sim.item() > DUPLICATE_SIM_THRESHOLD

    def add_new_category(self, category_name):
        # New user categories start at slot 1; slot 0 is reserved for the default.
        for i in range(DEFAULT_SLOT + 1, self.max_categories):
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
        top1_idx = torch.argmax(probs).item()
        # Fallback: if nothing known is confident enough, predict the default category.
        action = DEFAULT_SLOT if probs[top1_idx] < CONFIDENCE_THRESHOLD else top1_idx
        # Log-prob / prob of the action actually taken, so the policy update matches it.
        return action, dist.log_prob(torch.tensor(action, device=self.device)), probs[action], dist.entropy()

    def _calc_loss(self, log_prob, prob, c, w, rb, is_reward, entropy=None):
        rate = self.delta if is_reward else self.beta
        successive_val = c if is_reward else w
        scaling = 2.0 * (1.0 - torch.exp(
            -torch.tensor(float(rate * successive_val * rb), device=self.device)
        ))
        weight = scaling + (self.lambda_ * (1.0 - torch.tensor(float(prob.detach()), device=self.device)))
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

    def apply_feedback(self, correct, log_prob, prob, num_cats, entropy=None):
        """Sparse-reward policy update.

        correct=True : streak += 1. Reward only when streak % reward_streak == 0;
                       otherwise no policy update (zero reward).
        correct=False: penalty on every wrong answer; streak resets to 0.

        Returns (loss or None if no update happened, rewarded: bool).
        """
        if correct:
            self.c += 1
            self.w = 0
            if self.c % self.reward_streak != 0:
                return None, False
            v = self._calc_loss(log_prob, prob, self.c, self.w, float(num_cats), True, entropy=entropy)
        else:
            self.w += 1
            self.c = 0
            v = self._calc_loss(log_prob, prob, self.c, self.w, float(num_cats), False, entropy=entropy)

        self.loss_history.append(v)
        if entropy is not None:
            self.entropy_history.append(entropy.item())
        return v, correct

    def store_experience(self, features, target_idx):
        # New transitions enter at max priority (PER), so they get replayed soon.
        self.replay_buffer.add(features, target_idx, self.prev_correct_category)

    def replay_step(self):
        batch, positions, is_weights = self.replay_buffer.sample(self.replay_batch_size)
        if len(batch) < 2:
            return None
        feats = torch.stack([b['features'] for b in batch]).to(self.device)
        targets = torch.tensor([b['target_idx'] for b in batch], dtype=torch.long, device=self.device)
        prev_cats = torch.tensor(
            [[b['prev_cat_val'] / self.max_categories] for b in batch],
            dtype=torch.float32, device=self.device
        )
        w = torch.tensor(is_weights, dtype=torch.float32, device=self.device)

        logits = self.model.forward_batch(feats, self.active_mask.to(self.device), prev_cats)
        per_sample = F.cross_entropy(logits, targets, reduction='none')
        loss = (w * per_sample).mean()  # importance-sampling corrected loss
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Refresh priorities with the post-update per-sample errors.
        self.replay_buffer.update_priorities(positions, per_sample.detach().cpu().tolist())
        v = loss.item()
        self.replay_loss_history.append(v)
        return v

    def save_model(self):
        torch.save({
            'format_version': FORMAT_VERSION,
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

    def _migrate_v1(self, ckpt):
        """Shift a v1 checkpoint (categories started at slot 0) down one slot so the
        reserved DEFAULT_SLOT is free. Classifier rows move with their categories;
        the new default row is freshly initialized and the optimizer state is reset."""
        sd = dict(ckpt['model_state_dict'])
        W, b = sd['classifier_head.weight'], sd['classifier_head.bias']
        fresh = nn.Linear(W.shape[1], W.shape[0])
        new_W, new_b = fresh.weight.detach().clone(), fresh.bias.detach().clone()
        new_W[1:] = W[:-1]
        new_b[1:] = b[:-1]
        sd['classifier_head.weight'], sd['classifier_head.bias'] = new_W, new_b

        old_cats = ckpt['category_list']
        if old_cats[-1] is not None:
            print(f"Warning: last category '{old_cats[-1]}' dropped during checkpoint migration")
        old_mask = ckpt['active_mask'].cpu()
        mask = torch.zeros_like(old_mask)
        mask[DEFAULT_SLOT] = True
        mask[1:] = old_mask[:-1]
        ckpt['model_state_dict'] = sd
        ckpt['category_list'] = [DEFAULT_NAME] + old_cats[:-1]
        ckpt['active_mask'] = mask
        ckpt['optimizer_state_dict'] = None
        if ckpt.get('prev_correct_category', 0.0) > 0:
            ckpt['prev_correct_category'] = ckpt['prev_correct_category'] + 1
        print("Migrated v1 checkpoint: categories shifted to slots 1+, default slot added.")
        return ckpt

    def load_model(self):
        if not os.path.exists(CHECKPOINT_PATH):
            return False
        try:
            ckpt = torch.load(CHECKPOINT_PATH, map_location=self.device, weights_only=False)
            if ckpt.get('format_version', 1) < FORMAT_VERSION:
                ckpt = self._migrate_v1(ckpt)
            self.model.load_state_dict(ckpt['model_state_dict'])
            if ckpt.get('optimizer_state_dict') is not None:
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
