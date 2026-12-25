import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F


def getScore_nips(reward, cpa, cpa_constraint):
    beta = 2
    penalty = 1
    if cpa > cpa_constraint:
        coef = cpa_constraint / (cpa + 1e-10)
        penalty = pow(coef, beta)
    return penalty * reward


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config['n_embd'] % config['n_head'] == 0
        self.key = nn.Linear(config['n_embd'], config['n_embd'])
        self.query = nn.Linear(config['n_embd'], config['n_embd'])
        self.value = nn.Linear(config['n_embd'], config['n_embd'])

        self.attn_drop = nn.Dropout(config['attn_pdrop'])
        self.resid_drop = nn.Dropout(config['resid_pdrop'])

        self.register_buffer(
            "bias",
            torch.tril(torch.ones(config['n_ctx'], config['n_ctx'])).view(
                1, 1, config['n_ctx'], config['n_ctx']
            ),
        )
        self.register_buffer("masked_bias", torch.tensor(-1e4))

        self.proj = nn.Linear(config['n_embd'], config['n_embd'])
        self.n_head = config['n_head']

    def forward(self, x, mask):
        B, T, C = x.size()

        k = self.key(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = self.query(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = self.value(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        mask = mask.view(B, -1)[:, None, None, :]
        mask = (1.0 - mask) * -10000.0

        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = torch.where(self.bias[:, :, :T, :T].bool(), att, self.masked_bias.to(att.dtype))
        att = att + mask
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)

        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_drop(self.proj(y))
        return y


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln1 = nn.LayerNorm(config['n_embd'])
        self.ln2 = nn.LayerNorm(config['n_embd'])
        self.attn = CausalSelfAttention(config)
        self.mlp = nn.Sequential(
            nn.Linear(config['n_embd'], config['n_inner']),
            nn.GELU(),
            nn.Linear(config['n_inner'], config['n_embd']),
            nn.Dropout(config['resid_pdrop']),
        )

    def forward(self, inputs_embeds, attention_mask):
        x = inputs_embeds + self.attn(self.ln1(inputs_embeds), attention_mask)
        x = x + self.mlp(self.ln2(x))
        return x


class Critic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(Critic, self).__init__()
        self.q1_model = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, 1),
        )
        self.q2_model = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state, action):
        x = torch.cat([state, action], dim=-1)
        return self.q1_model(x), self.q2_model(x)

    def save_net(self, save_path):
        os.makedirs(save_path, exist_ok=True)
        file_path = os.path.join(save_path, 'GUIDE_critic_inverse.pt')
        torch.save(self.state_dict(), file_path)
        print(f'Model has been saved to {file_path}')


class InverseDynamicsModel(nn.Module):
    def __init__(self, state_dim, act_dim, hidden_dim=256, dropout=0.2):
        super().__init__()
        self.layer1 = nn.Sequential(
            nn.Linear(state_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.layer2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.layer3 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.layer4 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.out_layer = nn.Linear(hidden_dim, act_dim)

    def forward(self, state, next_state):
        x = torch.cat([state, next_state], dim=-1)
        x = self.layer1(x)
        x = self.layer2(x) + x
        x = self.layer3(x) + x
        x = self.layer4(x) + x
        return self.out_layer(x)


class DecisionTransformer(nn.Module):

    def __init__(
        self,
        state_dim,
        act_dim,
        state_mean,
        state_std,
        hidden_size=512,
        action_tanh=False,
        K=10,
        max_ep_len=48,
        scale=50,
        target_return=1,
        device="auto",
        learning_rate=1e-5,
        weight_decay=1e-4,
    ):
        super(DecisionTransformer, self).__init__()
        if device == "auto":
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = str(torch.device(device))

        self.length_times = 3
        self.hidden_size = hidden_size
        self.state_mean = state_mean
        self.state_std = state_std
        self.max_length = K
        self.max_ep_len = max_ep_len

        self.state_dim = state_dim
        self.act_dim = act_dim
        self.scale = scale
        self.target_return = target_return

        self.weight_decay = weight_decay
        self.learning_rate = learning_rate
        self.time_dim = 8
        self.critic = None

        self.id_model = InverseDynamicsModel(state_dim, act_dim, hidden_dim=256).to(self.device)

        self.block_config = {
            "n_ctx": 1024,
            "n_embd": self.hidden_size,
            "n_layer": 6,
            "n_head": 8,
            "n_inner": self.hidden_size,
            "activation_function": "gelu",
            "n_position": 1024,
            "resid_pdrop": 0.1,
            "attn_pdrop": 0.1,
        }
        block_config = self.block_config

        self.transformer = nn.ModuleList([Block(block_config) for _ in range(block_config['n_layer'])])

        self.embed_timestep = nn.Embedding(self.max_ep_len, self.time_dim)
        self.embed_return = nn.Linear(1, self.hidden_size)
        self.embed_state = nn.Linear(self.state_dim, self.hidden_size)
        self.embed_action = nn.Linear(self.act_dim, self.hidden_size)

        self.trans_return = nn.Linear(self.time_dim + self.hidden_size, self.hidden_size)
        self.trans_state = nn.Linear(self.time_dim + self.hidden_size, self.hidden_size)
        self.trans_action = nn.Linear(self.time_dim + self.hidden_size, self.hidden_size)

        self.embed_ln = nn.LayerNorm(self.hidden_size)
        self.predict_state = nn.Linear(self.hidden_size, self.state_dim)
        self.predict_action = nn.Sequential(
            *([nn.Linear(self.hidden_size, self.act_dim)] + ([nn.Tanh()] if action_tanh else []))
        )

        self.init_eval()

    def dt_parameters(self):
        return [p for name, p in self.named_parameters() if not name.startswith("id_model.")]

    def idm_parameters(self):
        return list(self.id_model.parameters())

    def forward(self, states, actions, returns_to_go, timesteps, attention_mask=None):
        batch_size, seq_length = states.shape[0], states.shape[1]

        if attention_mask is None:
            attention_mask = torch.ones((batch_size, seq_length), dtype=torch.long, device=states.device)

        state_embeddings = self.embed_state(states)
        action_embeddings = self.embed_action(actions)
        rtg_embeddings = self.embed_return(returns_to_go)
        time_embeddings = self.embed_timestep(timesteps)

        state_embeddings = self.trans_state(torch.cat((state_embeddings, time_embeddings), dim=-1))
        action_embeddings = self.trans_action(torch.cat((action_embeddings, time_embeddings), dim=-1))
        rtg_embeddings = self.trans_return(torch.cat((rtg_embeddings, time_embeddings), dim=-1))

        stacked_inputs = torch.stack(
            (rtg_embeddings, state_embeddings, action_embeddings), dim=1
        ).permute(0, 2, 1, 3).reshape(batch_size, self.length_times * seq_length, self.hidden_size)
        stacked_inputs = self.embed_ln(stacked_inputs)

        stacked_attention_mask = torch.stack(
            [attention_mask for _ in range(self.length_times)], dim=1
        ).permute(0, 2, 1).reshape(batch_size, self.length_times * seq_length).to(stacked_inputs.dtype)

        x = stacked_inputs
        for block in self.transformer:
            x = block(x, stacked_attention_mask)

        x = x.reshape(batch_size, seq_length, self.length_times, self.hidden_size).permute(0, 2, 1, 3)

        action_preds = self.predict_action(x[:, 1])
        state_preds = self.predict_state(x[:, 1])
        return x, action_preds, state_preds

    def get_action(self, states, actions, returns_to_go, timesteps):
        states = states.reshape(1, -1, self.state_dim)
        actions = actions.reshape(1, -1, self.act_dim)
        returns_to_go = returns_to_go.reshape(1, -1, 1)
        timesteps = timesteps.reshape(1, -1)

        if self.max_length is not None:
            states = states[:, -self.max_length:]
            actions = actions[:, -self.max_length:]
            returns_to_go = returns_to_go[:, -self.max_length:]
            timesteps = timesteps[:, -self.max_length:]

            pad_len = self.max_length - states.shape[1]
            attention_mask = torch.cat(
                [torch.zeros(pad_len, device=states.device), torch.ones(states.shape[1], device=states.device)]
            ).to(dtype=torch.long).reshape(1, -1)
            states = torch.cat(
                [torch.zeros((1, pad_len, self.state_dim), device=states.device), states], dim=1
            ).to(dtype=torch.float32)
            actions = torch.cat(
                [torch.zeros((1, pad_len, self.act_dim), device=actions.device), actions], dim=1
            ).to(dtype=torch.float32)
            returns_to_go = torch.cat(
                [torch.zeros((1, pad_len, 1), device=returns_to_go.device), returns_to_go], dim=1
            ).to(dtype=torch.float32)
            timesteps = torch.cat(
                [torch.zeros((1, pad_len), device=timesteps.device), timesteps], dim=1
            ).to(dtype=torch.long)
        else:
            attention_mask = None

        x, action_preds, state_preds = self.forward(
            states=states,
            actions=actions,
            returns_to_go=returns_to_go,
            timesteps=timesteps,
            attention_mask=attention_mask,
        )
        return x, action_preds[0, -1], state_preds[0, -1]

    @torch.no_grad()
    def take_action_inverse(
        self,
        state,
        actual_executed_action=None,
        target_return=None,
        pre_reward=None,
        pre_cost=None,
        cpa_constrain=None,
    ):
        self.eval()
        device = self.device

        if self.eval_states is None:
            self.eval_states = torch.from_numpy(state).reshape(1, self.state_dim).to(device)
            ep_return = target_return.to(device) if isinstance(target_return, torch.Tensor) else (
                target_return if target_return is not None else self.target_return
            )
            self.eval_target_return = torch.tensor(ep_return, dtype=torch.float32, device=device).reshape(1, 1)
            self.eval_actions = torch.zeros((1, self.act_dim), dtype=torch.float32, device=device)
            self.eval_timesteps = torch.tensor(0, dtype=torch.long, device=device).reshape(1, 1)
        else:
            assert pre_reward is not None
            cur_state = torch.from_numpy(state).reshape(1, self.state_dim).to(device)
            self.eval_states = torch.cat([self.eval_states, cur_state], dim=0)

            if actual_executed_action is not None:
                self.eval_actions[-1] = torch.from_numpy(actual_executed_action).reshape(1, self.act_dim).to(device)
            self.eval_actions = torch.cat([self.eval_actions, torch.zeros((1, self.act_dim), device=device)], dim=0)

            pred_return = self.eval_target_return[0, -1] - (pre_reward / self.scale)
            self.eval_target_return = torch.cat([self.eval_target_return, pred_return.reshape(1, 1)], dim=1)

            next_step = torch.clamp(self.eval_timesteps[:, -1:] + 1, max=self.max_ep_len - 1)
            self.eval_timesteps = torch.cat([self.eval_timesteps, next_step], dim=1)

        mean = torch.tensor(self.state_mean, dtype=torch.float32, device=device)
        std = torch.tensor(self.state_std, dtype=torch.float32, device=device)
        normalized_states = (self.eval_states.to(dtype=torch.float32) - mean) / std

        _, action_dt, state_pred_next = self.get_action(
            normalized_states,
            self.eval_actions.to(dtype=torch.float32),
            self.eval_target_return.to(dtype=torch.float32),
            self.eval_timesteps.to(dtype=torch.long),
        )
        action_dt = action_dt.unsqueeze(0).to(dtype=torch.float32)

        last_state = normalized_states[-1].unsqueeze(0).to(dtype=torch.float32)
        next_state_pred = state_pred_next.unsqueeze(0).to(dtype=torch.float32)
        action_idm = self.id_model(last_state, next_state_pred).to(dtype=torch.float32)

        if self.critic is None:
            self.eval_actions[-1] = action_dt.detach()
            return action_dt.squeeze(0).detach().cpu().numpy()

        q1_dt, q2_dt = self.critic(last_state, action_dt)
        q_dt = torch.min(q1_dt, q2_dt)
        q1_idm, q2_idm = self.critic(last_state, action_idm)
        q_idm = torch.min(q1_idm, q2_idm)

        chosen_action = action_dt if q_dt.item() >= q_idm.item() else action_idm
        self.eval_actions[-1] = chosen_action.detach()
        return chosen_action.squeeze(0).detach().cpu().numpy()

    def init_eval(self):
        self.eval_states = None
        self.eval_actions = torch.zeros((0, self.act_dim), dtype=torch.float32, device=self.device)
        self.eval_target_return = None
        self.eval_timesteps = torch.tensor(0, dtype=torch.long, device=self.device).reshape(1, 1)

    def save_net(self, save_path):
        os.makedirs(save_path, exist_ok=True)
        file_path = os.path.join(save_path, 'GUIDE.pt')
        torch.save(self.state_dict(), file_path)
        print(f'Model has been saved to {file_path}')

    def save_jit(self, save_path):
        os.makedirs(save_path, exist_ok=True)
        jit_model = torch.jit.script(self.cpu())
        torch.jit.save(jit_model, f'{save_path}/dt_model.pth')

    def load_net(self, load_path="saved_model/GUIDE/GUIDE.pt", device=None, critic_path=None, idm_path=None):
        device = device or self.device
        self.load_state_dict(torch.load(load_path, map_location=device), strict=True)
        print(f'Model loaded from {load_path} to device {self.device}')

        if critic_path is not None:
            self.critic = Critic(self.state_dim, self.act_dim).to(self.device)
            self.critic.load_state_dict(torch.load(critic_path, map_location=device), strict=True)
            self.critic.eval()
            print(f'Critic model loaded from {critic_path} to device {self.device}')

        if idm_path is not None:
            if not hasattr(self, "id_model") or self.id_model is None:
                self.id_model = InverseDynamicsModel(self.state_dim, self.act_dim, hidden_dim=256).to(self.device)
            self.id_model.load_state_dict(torch.load(idm_path, map_location=device), strict=True)
            self.id_model.eval()
            print(f'IDM model loaded from {idm_path} to device {self.device}')

    def save_idm(self, save_path):
        os.makedirs(save_path, exist_ok=True)
        file_path = os.path.join(save_path, 'GUIDE_idm.pt')
        torch.save(self.id_model.state_dict(), file_path)
        print(f'ID Model has been saved to {file_path}')
