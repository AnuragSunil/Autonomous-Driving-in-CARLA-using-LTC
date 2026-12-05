import torch
import torch.nn as nn
from torch.distributions import Normal
from ncps.torch import LTC
from ncps.wirings import FullyConnected


class ActorCritic(nn.Module):
    """LTC actor (stateful across timesteps) with an MLP critic."""

    def __init__(self, obs_dim, action_dim, action_std_init, hidden_units=100, mixed_memory=True):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_units = hidden_units
        self.mixed_memory = mixed_memory
        # With mixed memory the LTC carries (hidden, cell); we store them concatenated as one tensor.
        self.state_size = hidden_units * (2 if mixed_memory else 1)

        # Buffer so it follows .to(device) and is saved/restored with the weights.
        self.register_buffer('action_std', torch.full((action_dim,), float(action_std_init)))

        self.actor = LTC(
            input_size=obs_dim,
            units=FullyConnected(hidden_units),
            return_sequences=True,
            batch_first=True,
            mixed_memory=mixed_memory,
        )
        self.actor_head = nn.Linear(hidden_units, action_dim)
        # Start with ~0.25 throttle ((a+1)/2 with a=-0.5) so a random policy doesn't hit the speed cutoff.
        with torch.no_grad():
            self.actor_head.weight.mul_(0.1)
            self.actor_head.bias.zero_()
            if action_dim > 1:
                self.actor_head.bias[1] = -0.5

        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 500),
            nn.Tanh(),
            nn.Linear(500, 300),
            nn.Tanh(),
            nn.Linear(300, 100),
            nn.Tanh(),
            nn.Linear(100, 1),
        )

    def forward(self):
        raise NotImplementedError

    def actor_parameters(self):
        return list(self.actor.parameters()) + list(self.actor_head.parameters())

    def set_action_std(self, new_action_std):
        self.action_std.fill_(float(new_action_std))

    def initial_hidden(self, batch_size=1):
        return torch.zeros(batch_size, self.state_size, device=self.action_std.device)

    def _distribution(self, obs_seq, hx):
        # obs_seq: [B, T, obs_dim], hx: [B, state_size]
        if self.mixed_memory:
            hx = (hx[:, :self.hidden_units], hx[:, self.hidden_units:])
        out, new_hx = self.actor(obs_seq, hx)
        if self.mixed_memory:
            new_hx = torch.cat(new_hx, dim=-1)
        mean = self.actor_head(out)
        return Normal(mean, self.action_std), new_hx

    def act(self, obs, hx, deterministic=False):
        """One environment step. obs: [obs_dim], hx: [1, hidden_units]."""
        dist, new_hx = self._distribution(obs.view(1, 1, -1), hx)
        action = dist.mean if deterministic else dist.sample()
        log_prob = dist.log_prob(action).sum(-1)
        return action[0, 0], log_prob[0, 0], new_hx

    def evaluate(self, obs_seq, hx0, actions_seq):
        """Re-run stored sequences. Returns log_probs, entropy, values, each [B, T]."""
        dist, _ = self._distribution(obs_seq, hx0)
        log_probs = dist.log_prob(actions_seq).sum(-1)
        entropy = dist.entropy().sum(-1)
        values = self.critic(obs_seq).squeeze(-1)
        return log_probs, entropy, values
