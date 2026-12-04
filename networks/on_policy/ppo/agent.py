import copy
import os
import numpy as np
import torch
import torch.nn as nn
from networks.on_policy.ppo.ppo import ActorCritic
from parameters import *

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

GAE_LAMBDA = 0.95


class Buffer:
    def __init__(self):
        self.clear()

    def clear(self):
        self.observation = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.dones = []
        self.hidden = []  # LTC hidden state *before* each step

    def __len__(self):
        return len(self.observation)


class PPOAgent(object):
    def __init__(self, town, action_std_init=0.4, obs_dim=133, action_dim=2, learning_rate=None):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.clip = POLICY_CLIP
        self.gamma = GAMMA
        self.n_updates_per_iteration = PPO_EPOCHS
        self.seq_len = PPO_SEQ_LEN
        self.minibatch_seqs = PPO_MINIBATCH_SEQS
        self.action_std = action_std_init
        self.town = town
        self.device = device
        self.memory = Buffer()

        self.policy = ActorCritic(obs_dim, action_dim, action_std_init, LTC_UNITS).to(device)
        self.optimizer = torch.optim.Adam([
            {'params': self.policy.actor_parameters(), 'lr': learning_rate or PPO_LEARNING_RATE_ACTOR},
            {'params': self.policy.critic.parameters(), 'lr': learning_rate or PPO_LEARNING_RATE_CRITIC},
        ])
        self.MseLoss = nn.MSELoss()
        self.hx = self.policy.initial_hidden(1)

    # ---------------------------------------------------------- acting
    def reset_episode(self):
        self.hx = self.policy.initial_hidden(1)

    def get_action(self, obs, train):
        """Returns a [1, action_dim] CPU tensor, which is what CarlaEnvironment.step expects."""
        if isinstance(obs, np.ndarray):
            obs = torch.tensor(obs, dtype=torch.float32)
        obs = obs.detach().to(self.device).float()

        with torch.no_grad():
            hx_before = self.hx
            action, log_prob, self.hx = self.policy.act(obs, hx_before, deterministic=not train)

        if train:
            self.memory.observation.append(obs)
            self.memory.actions.append(action)
            self.memory.log_probs.append(log_prob)
            self.memory.hidden.append(hx_before[0])
        return action.detach().cpu().unsqueeze(0)

    def store_transition(self, reward, done):
        self.memory.rewards.append(float(reward))
        self.memory.dones.append(bool(done))

    def end_episode(self):
        """Mark the last stored step terminal (done, truncation or env failure)."""
        if self.memory.dones:
            self.memory.dones[-1] = True
        self.reset_episode()

    # ------------------------------------------------------- std decay
    def set_action_std(self, new_action_std):
        self.action_std = new_action_std
        self.policy.set_action_std(new_action_std)

    def decay_action_std(self, action_std_decay_rate, min_action_std):
        self.set_action_std(max(self.action_std - action_std_decay_rate, min_action_std))
        return self.action_std

    # -------------------------------------------------------- learning
    def _make_sequences(self, obs, actions, old_logp, adv, ret, hidden, dones):
        """Split the flat buffer into chunks that never cross an episode boundary."""
        starts = []
        n = obs.size(0)
        start = 0
        for i in range(n):
            if dones[i] or i - start + 1 == self.seq_len or i == n - 1:
                starts.append((start, i + 1))
                start = i + 1

        B, T = len(starts), self.seq_len
        o = torch.zeros(B, T, self.obs_dim, device=self.device)
        a = torch.zeros(B, T, self.action_dim, device=self.device)
        lp = torch.zeros(B, T, device=self.device)
        ad = torch.zeros(B, T, device=self.device)
        rt = torch.zeros(B, T, device=self.device)
        mask = torch.zeros(B, T, device=self.device)
        h0 = torch.zeros(B, hidden.size(-1), device=self.device)
        for b, (s, e) in enumerate(starts):
            L = e - s
            o[b, :L], a[b, :L], lp[b, :L] = obs[s:e], actions[s:e], old_logp[s:e]
            ad[b, :L], rt[b, :L], mask[b, :L] = adv[s:e], ret[s:e], 1.0
            h0[b] = hidden[s]
        return o, a, lp, ad, rt, mask, h0

    def learn(self):
        mem = self.memory
        n = min(len(mem.observation), len(mem.rewards), len(mem.dones))
        if n == 0:
            return None

        obs = torch.stack(mem.observation[:n]).to(self.device)
        actions = torch.stack(mem.actions[:n]).to(self.device)
        old_logp = torch.stack(mem.log_probs[:n]).to(self.device)
        hidden = torch.stack(mem.hidden[:n]).to(self.device)
        rewards = mem.rewards[:n]
        dones = mem.dones[:n]
        dones[-1] = True  # never bootstrap across the end of the buffer

        with torch.no_grad():
            values = self.policy.critic(obs).squeeze(-1).cpu().numpy()

        adv = np.zeros(n, dtype=np.float32)
        last = 0.0
        for t in reversed(range(n)):
            next_value = 0.0 if dones[t] else values[t + 1]
            next_adv = 0.0 if dones[t] else last
            delta = rewards[t] + self.gamma * next_value - values[t]
            last = delta + self.gamma * GAE_LAMBDA * next_adv
            adv[t] = last
        ret = torch.tensor(adv + values, dtype=torch.float32, device=self.device)
        adv = torch.tensor(adv, dtype=torch.float32, device=self.device)
        adv = (adv - adv.mean()) / (adv.std() + 1e-7) if n > 1 else adv

        o, a, lp, ad, rt, mask, h0 = self._make_sequences(obs, actions, old_logp, adv, ret, hidden, dones)
        num_seq = o.size(0)

        stats = {}
        skipped = 0
        snapshot = copy.deepcopy((self.policy.state_dict(), self.optimizer.state_dict()))
        for _ in range(self.n_updates_per_iteration):
            perm = torch.randperm(num_seq, device=self.device)
            for i in range(0, num_seq, self.minibatch_seqs):
                idx = perm[i:i + self.minibatch_seqs]
                m = mask[idx]
                denom = m.sum().clamp(min=1.0)

                try:
                    logp, entropy, vals = self.policy.evaluate(o[idx], h0[idx], a[idx])
                except ValueError:
                    print("learn(): non-finite actor output, restoring weights from before this update")
                    self.policy.load_state_dict(snapshot[0])
                    self.optimizer.load_state_dict(snapshot[1])
                    mem.clear()
                    return None
                ratios = torch.exp((logp - lp[idx]).clamp(-20.0, 20.0))
                surr1 = ratios * ad[idx]
                surr2 = torch.clamp(ratios, 1 - self.clip, 1 + self.clip) * ad[idx]

                policy_loss = -(torch.min(surr1, surr2) * m).sum() / denom
                value_loss = (((vals - rt[idx]) ** 2) * m).sum() / denom
                entropy_bonus = (entropy * m).sum() / denom
                loss = policy_loss + 0.5 * value_loss - 0.01 * entropy_bonus

                self.optimizer.zero_grad()
                if not torch.isfinite(loss):
                    skipped += 1
                    continue
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                if not torch.isfinite(grad_norm):
                    self.optimizer.zero_grad()
                    skipped += 1
                    continue
                self.optimizer.step()
                if not all(torch.isfinite(p).all() for p in self.policy.parameters()):
                    print("learn(): weights became non-finite, restoring weights from before this update")
                    self.policy.load_state_dict(snapshot[0])
                    self.optimizer.load_state_dict(snapshot[1])
                    mem.clear()
                    return None

                stats = {'policy_loss': policy_loss.item(), 'value_loss': value_loss.item(),
                         'entropy': entropy_bonus.item()}

        if skipped:
            print(f"learn(): skipped {skipped} minibatch update(s) with non-finite loss/gradient")
        mem.clear()
        return stats

    # ------------------------------------------------------ checkpoints
    def _ckpt_path(self):
        return os.path.join(PPO_CHECKPOINT_DIR, self.town, 'ppo_ltc_latest.pt')

    def save(self, **meta):
        if not all(torch.isfinite(p).all() for p in self.policy.parameters()):
            print("Skipping checkpoint save: policy has non-finite weights")
            return
        path = self._ckpt_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({'policy': self.policy.state_dict(),
                    'optimizer': self.optimizer.state_dict(),
                    'action_std': self.action_std,
                    'meta': meta}, path + '.tmp')
        os.replace(path + '.tmp', path)

    def load(self):
        """Returns the saved meta dict, or None if there is no checkpoint."""
        path = self._ckpt_path()
        if not os.path.exists(path):
            return None
        ckpt = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(ckpt['policy'])
        self.optimizer.load_state_dict(ckpt['optimizer'])
        self.set_action_std(ckpt['action_std'])
        return ckpt['meta']
