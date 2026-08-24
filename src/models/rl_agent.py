import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from collections import deque


class RLDecisionAgent(nn.Module):
    def __init__(self, state_dim, action_dim=4, hidden_dim=128, lr=1e-4):
        super(RLDecisionAgent, self).__init__()
        
        self.action_dim = action_dim
        
        self.policy_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
        
        self.value_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
        self.optimizer = optim.Adam(
            list(self.policy_net.parameters()) + list(self.value_net.parameters()),
            lr=lr
        )
        
        self.memory = deque(maxlen=10000)
        self.gamma = 0.99
        
    def forward(self, state):
        return self.policy_net(state)
    
    def get_action(self, state, exploration_rate=0.1):
        with torch.no_grad():
            logits = self.policy_net(state)
            probs = F.softmax(logits, dim=-1)
            
            if np.random.random() < exploration_rate:
                action = np.random.randint(0, self.action_dim)
            else:
                action = torch.argmax(probs, dim=-1).item()
            
            return action, probs.squeeze().cpu().numpy()
    
    def store_transition(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))
    
    def train_step(self, batch_size=32):
        if len(self.memory) < batch_size:
            return 0.0
        
        indices = np.random.choice(len(self.memory), batch_size, replace=False)
        batch = [self.memory[i] for i in indices]
        
        device = next(self.policy_net.parameters()).device
        states = torch.FloatTensor(np.array([t[0] for t in batch])).to(device)
        actions = torch.LongTensor([t[1] for t in batch]).to(device)
        rewards = torch.FloatTensor([t[2] for t in batch]).to(device)
        next_states = torch.FloatTensor(np.array([t[3] for t in batch])).to(device)
        dones = torch.FloatTensor([t[4] for t in batch]).to(device)
        
        with torch.no_grad():
            next_values = self.value_net(next_states).squeeze()
            target_values = rewards + self.gamma * next_values * (1 - dones)
        
        current_values = self.value_net(states).squeeze()
        value_loss = F.mse_loss(current_values, target_values)
        
        advantages = target_values - current_values.detach()
        
        logits = self.policy_net(states)
        log_probs = F.log_softmax(logits, dim=-1)
        action_log_probs = log_probs.gather(1, actions.unsqueeze(1)).squeeze()
        policy_loss = -(action_log_probs * advantages).mean()
        
        entropy = -(F.softmax(logits, dim=-1) * log_probs).sum(dim=-1).mean()
        policy_loss = policy_loss - 0.01 * entropy
        
        total_loss = policy_loss + 0.5 * value_loss
        
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        torch.nn.utils.clip_grad_norm_(self.value_net.parameters(), 1.0)
        self.optimizer.step()
        
        return total_loss.item()
    
    def get_state_features(self, errors, gnn_weights, loss_trend, cloud_intensity, norm_change, stability):
        state = np.concatenate([
            [np.mean(errors), np.std(errors)],
            [self._compute_entropy(gnn_weights)],
            [loss_trend],
            [cloud_intensity],
            [norm_change],
            [stability]
        ])
        return state
    
    def _compute_entropy(self, weights):
        if isinstance(weights, torch.Tensor):
            weights = weights.detach().cpu().numpy()
        weights = np.array(weights).flatten()
        weights = weights / (weights.sum() + 1e-8)
        entropy = -np.sum(weights * np.log(weights + 1e-8))
        return entropy
