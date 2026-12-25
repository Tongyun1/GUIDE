import argparse
import os
import pickle
import sys
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

from bidding_train_env.common.utils import save_normalize_dict
from bidding_train_env.baseline.GUIDE.utils import EpisodeReplayBuffer
from bidding_train_env.baseline.GUIDE.dt_baselines import DecisionTransformer, Critic


def parse_args():
    parser = argparse.ArgumentParser(description="Train Decision Transformer with IDM and Critic")

    parser.add_argument('--data_path', type=str, default="data/trajectory/trajectory_data.csv")
    parser.add_argument('--sparse_data', action='store_true', default=True)
    parser.add_argument('--state_dim', type=int, default=16)
    parser.add_argument('--act_dim', type=int, default=1)

    parser.add_argument('--step_num', type=int, default=16000)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--learning_rate', '--critic_lr', dest='critic_lr', type=float, default=3e-4)
    parser.add_argument('--actor_lr', type=float, default=1e-5)
    parser.add_argument('--idm_lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--warmup_steps', type=int, default=0)
    parser.add_argument('--discount', type=float, default=0.99)
    parser.add_argument('--tau', type=float, default=0.005)
    parser.add_argument('--alpha', type=float, default=1.0)
    parser.add_argument('--detach_steps', type=int, default=500)

    parser.add_argument('--replay_buffer_path', type=str, default="./replay_buffer.pkl")
    parser.add_argument('--results_dir_base', type=str, default="results")
    parser.add_argument('--model_save_dir', type=str, default="saved_model/GUIDE")

    parser.add_argument('--device', type=str, default="auto", choices=["auto", "cpu", "cuda"])

    return parser.parse_args()


def main():
    args = parse_args()

    if args.device == "auto":
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device

    buffer_dir = os.path.dirname(args.replay_buffer_path)
    if buffer_dir:
        os.makedirs(buffer_dir, exist_ok=True)
    if os.path.exists(args.replay_buffer_path):
        with open(args.replay_buffer_path, "rb") as f:
            replay_buffer = pickle.load(f)
    else:
        replay_buffer = EpisodeReplayBuffer(
            state_dim=args.state_dim,
            act_dim=args.act_dim,
            data_path=args.data_path,
            sparse_data=args.sparse_data,
        )
        with open(args.replay_buffer_path, "wb") as f:
            pickle.dump(replay_buffer, f)

    os.makedirs(args.model_save_dir, exist_ok=True)
    save_normalize_dict(
        {"state_mean": replay_buffer.state_mean, "state_std": replay_buffer.state_std},
        args.model_save_dir,
    )
    replay_buffer.scale = 50

    model = DecisionTransformer(
        state_dim=args.state_dim,
        act_dim=args.act_dim,
        state_mean=replay_buffer.state_mean,
        state_std=replay_buffer.state_std,
        device=device,
        learning_rate=args.actor_lr,
        weight_decay=args.weight_decay,
    ).to(device)

    critic = Critic(args.state_dim, args.act_dim, hidden_dim=256).to(device)
    critic_target = Critic(args.state_dim, args.act_dim, hidden_dim=256).to(device)
    critic_target.load_state_dict(critic.state_dict())

    dt_params = model.dt_parameters()
    idm_params = model.idm_parameters()

    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=args.critic_lr)
    actor_optimizer = torch.optim.AdamW(dt_params, lr=args.actor_lr, weight_decay=args.weight_decay)
    idm_optimizer = torch.optim.Adam(idm_params, lr=args.idm_lr)

    actor_scheduler = None
    if args.warmup_steps > 0:
        actor_scheduler = torch.optim.lr_scheduler.LambdaLR(
            actor_optimizer,
            lr_lambda=lambda step: min((step + 1) / args.warmup_steps, 1.0),
        )

    sampler = WeightedRandomSampler(
        weights=replay_buffer.p_sample,
        num_samples=args.step_num * args.batch_size,
        replacement=True,
    )
    dataloader = DataLoader(replay_buffer, batch_size=args.batch_size, sampler=sampler)

    model.train()

    for i, batch in enumerate(dataloader):
        if i >= args.step_num:
            break

        states, actions, rewards, dones, rtg, timesteps, attention_mask, _, _, _ = batch
        states = states.to(device)
        actions = actions.to(device)
        rewards = rewards.to(device)
        dones = dones.to(device)
        rtg = rtg.to(device)
        timesteps = timesteps.to(device)
        attention_mask = attention_mask.to(device)

        _, action_preds, state_preds = model.forward(
            states, actions, rtg[:, :-1], timesteps, attention_mask=attention_mask
        )

        valid_mask = attention_mask.reshape(-1) > 0
        act_pred_vec = action_preds.reshape(-1, args.act_dim)[valid_mask]
        action_target_vec = actions.reshape(-1, args.act_dim)[valid_mask]
        bc_loss = F.mse_loss(act_pred_vec, action_target_vec)

        transition_mask = (
            (attention_mask[:, :-1] > 0) & (attention_mask[:, 1:] > 0) & (dones[:, :-1] == 0)
        ).reshape(-1)

        if transition_mask.any():
            state_pred_next_vec = state_preds[:, :-1, :].reshape(-1, args.state_dim)[transition_mask]
            state_next_target_vec = states[:, 1:, :].reshape(-1, args.state_dim)[transition_mask]
            state_loss = F.mse_loss(state_pred_next_vec, state_next_target_vec)

            state_cur_idm = states[:, :-1, :].reshape(-1, args.state_dim)[transition_mask]
            action_target_idm = actions[:, :-1, :].reshape(-1, args.act_dim)[transition_mask]
        else:
            state_pred_next_vec = None
            state_loss = state_preds.new_tensor(0.0)

        if i < args.detach_steps:
            if state_pred_next_vec is not None:
                action_pred_idm = model.id_model(state_cur_idm, state_pred_next_vec.detach())
                idm_loss_predict = F.mse_loss(action_pred_idm, action_target_idm)

                idm_optimizer.zero_grad()
                idm_loss_predict.backward()
                torch.nn.utils.clip_grad_norm_(idm_params, 1.0)
                idm_optimizer.step()
            else:
                idm_loss_predict = state_preds.new_tensor(0.0)
        else:
            if state_pred_next_vec is not None:
                action_pred_idm = model.id_model(state_cur_idm, state_pred_next_vec)
                idm_loss_predict = F.mse_loss(action_pred_idm, action_target_idm)
            else:
                idm_loss_predict = state_preds.new_tensor(0.0)

        parts_s, parts_a, parts_y = [], [], []
        if transition_mask.any():
            states_nt = states[:, :-1, :].reshape(-1, args.state_dim)[transition_mask]
            actions_nt = actions[:, :-1, :].reshape(-1, args.act_dim)[transition_mask]
            s_next_nt = states[:, 1:, :].reshape(-1, args.state_dim)[transition_mask]
            a_next_nt = action_preds[:, 1:, :].reshape(-1, args.act_dim)[transition_mask]
            rewards_nt = rewards[:, :-1].reshape(-1, 1)[transition_mask]
            with torch.no_grad():
                target_q1, target_q2 = critic_target(s_next_nt, a_next_nt)
                td_target_nt = rewards_nt + args.discount * torch.min(target_q1, target_q2)
            parts_s.append(states_nt)
            parts_a.append(actions_nt)
            parts_y.append(td_target_nt)

        term_mask = ((attention_mask > 0) & (dones == 1)).reshape(-1)
        if term_mask.any():
            parts_s.append(states.reshape(-1, args.state_dim)[term_mask])
            parts_a.append(actions.reshape(-1, args.act_dim)[term_mask])
            parts_y.append(rewards.reshape(-1, 1)[term_mask])

        states_q = torch.cat(parts_s, dim=0)
        actions_q = torch.cat(parts_a, dim=0)
        td_target = torch.cat(parts_y, dim=0)

        current_q1, current_q2 = critic(states_q, actions_q)
        critic_loss = F.mse_loss(current_q1, td_target) + F.mse_loss(current_q2, td_target)

        critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
        critic_optimizer.step()

        states_all_valid = states.reshape(-1, args.state_dim)[valid_mask]
        act_pred_vec_full = action_preds.reshape(-1, args.act_dim)[valid_mask]
        for param in critic.parameters():
            param.requires_grad_(False)
        try:
            q1_new, q2_new = critic(states_all_valid, act_pred_vec_full)
            actor_q_loss = -torch.mean(torch.min(q1_new, q2_new))

            if i < args.detach_steps:
                actor_loss = bc_loss + args.alpha * actor_q_loss + state_loss
            else:
                actor_loss = bc_loss + args.alpha * actor_q_loss + state_loss + idm_loss_predict

            actor_optimizer.zero_grad()
            if i >= args.detach_steps:
                idm_optimizer.zero_grad()
            actor_loss.backward()
        finally:
            for param in critic.parameters():
                param.requires_grad_(True)

        torch.nn.utils.clip_grad_norm_(dt_params, 1.0)
        actor_optimizer.step()
        if i >= args.detach_steps:
            torch.nn.utils.clip_grad_norm_(idm_params, 1.0)
            idm_optimizer.step()

        if actor_scheduler is not None:
            actor_scheduler.step()

        for param, target_param in zip(critic.parameters(), critic_target.parameters()):
            target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)

        completed = i + 1
        if completed == 1 or completed % 1000 == 0:
            print(
                f"Step {completed}/{args.step_num} | "
                f"BC: {bc_loss.item():.4f}, "
                f"State: {state_loss.item():.4f}, "
                f"Actor Q: {actor_q_loss.item():.4f}, "
                f"Critic: {critic_loss.item():.4f}, "
                f"IDM: {idm_loss_predict.item():.4f}"
            )

        if completed % 1000 == 0 or completed == args.step_num:
            ckpt_dir = os.path.join(args.model_save_dir, str(completed))
            os.makedirs(ckpt_dir, exist_ok=True)
            model.save_net(ckpt_dir)
            critic.save_net(ckpt_dir)
            model.save_idm(ckpt_dir)
            save_normalize_dict(
                {"state_mean": replay_buffer.state_mean, "state_std": replay_buffer.state_std},
                ckpt_dir,
            )

    model.save_net(args.model_save_dir)
    critic.save_net(args.model_save_dir)
    model.save_idm(args.model_save_dir)

    print("Training completed.")
    print(f"Models saved in: {args.model_save_dir}")


if __name__ == "__main__":
    main()
