import sys
import random
import argparse
import traceback
import numpy as np
import torch
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter
from networks.on_policy.ppo.agent import PPOAgent
from parameters import *

UPDATE_EVERY_STEPS = 1024


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp-name', type=str, help='name of the experiment')
    parser.add_argument('--env-name', type=str, default='carla', help='name of the simulation environment')
    parser.add_argument('--learning-rate', type=float, default=PPO_LEARNING_RATE_ACTOR, help='learning rate of the optimizer')
    parser.add_argument('--seed', type=int, default=SEED, help='seed of the experiment')
    parser.add_argument('--total-timesteps', type=int, default=TOTAL_TIMESTEPS, help='total timesteps of the experiment')
    parser.add_argument('--action-std-init', type=float, default=ACTION_STD_INIT, help='initial exploration noise')
    parser.add_argument('--test-timesteps', type=int, default=TEST_TIMESTEPS, help='timesteps to test our model')
    parser.add_argument('--episode-length', type=int, default=EPISODE_LENGTH, help='max timesteps in an episode')
    parser.add_argument('--train', default=True, type=boolean_string, help='is it training?')
    parser.add_argument('--town', type=str, default="Town07", help='which town do you like?')
    parser.add_argument('--load-checkpoint', type=boolean_string, default=MODEL_LOAD, help='resume training?')
    parser.add_argument('--torch-deterministic', type=boolean_string, default=True, help='torch.backends.cudnn.deterministic')
    return parser.parse_args()


def boolean_string(s):
    if s not in {'False', 'True'}:
        raise ValueError('Not a valid boolean string')
    return s == 'True'


def run_episode(env, agent, encode, episode_length, train):
    """Runs one episode. Returns (reward, steps, info) or None if the env failed on reset."""
    observation = env.reset()
    if observation is None:
        return None
    observation = encode.process(observation)
    agent.reset_episode()

    ep_reward, steps, info = 0.0, 0, [0, 0, 'none']
    for _ in range(episode_length):
        action = agent.get_action(observation, train=train)
        result = env.step(action)
        if result is None:  # env.step swallowed an exception and cleaned up
            if train:
                agent.memory.rewards.append(0.0)
                agent.memory.dones.append(True)
            info = [info[0], info[1], 'env_error']
            break
        observation, reward, done, info = result
        steps += 1
        ep_reward += reward
        if train:
            agent.store_transition(reward, done)
        if done:
            break
        observation = encode.process(observation)

    if train:
        agent.end_episode()
    return ep_reward, steps, info


def runner():
    args = parse_args()
    exp_name = args.exp_name
    train = args.train
    town = args.town

    if exp_name != 'ppo':
        sys.exit("--exp-name must be 'ppo'")

    from encoder_init import EncodeState
    from simulation.connection import ClientConnection
    from simulation.environment import CarlaEnvironment

    tag = f"runs/{exp_name}_ltc_{args.action_std_init}_{int(args.total_timesteps)}{'' if train else '_TEST'}/{town}"
    writer = SummaryWriter(tag)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    action_std_decay_rate = 0.05
    min_action_std = 0.05
    action_std_decay_freq = 5e5

    try:
        client, world = ClientConnection(town).setup()
    except Exception:
        traceback.print_exc()
        return

    try:
        env = CarlaEnvironment(client, world, town) if train else CarlaEnvironment(client, world, town, checkpoint_frequency=None)
    except Exception:
        traceback.print_exc()
        return

    encode = EncodeState(LATENT_DIM)
    agent = PPOAgent(town, args.action_std_init, learning_rate=args.learning_rate)

    timestep, episode, scores, reasons = 0, 0, [], []
    end_reasons = ('speed', 'collision', 'deviation', 'stalled', 'timeout', 'route_end', 'env_error')
    if args.load_checkpoint or not train:
        meta = agent.load()
        if meta is None:
            if not train:
                sys.exit(f"No checkpoint found in {PPO_CHECKPOINT_DIR}{town}")
            print("No checkpoint found, training from scratch.")
        else:
            timestep, episode = meta.get('timestep', 0), meta.get('episode', 0)
            print(f"Resumed from checkpoint: episode {episode}, timestep {timestep}")

    last_decay = timestep // int(action_std_decay_freq)
    try:
        limit = args.total_timesteps if train else args.test_timesteps
        while timestep < limit:
            t1 = datetime.now()
            try:
                out = run_episode(env, agent, encode, args.episode_length, train)
            except Exception:
                traceback.print_exc()
                continue
            if out is None:
                continue
            ep_reward, steps, info = out
            timestep += steps
            episode += 1
            scores.append(ep_reward)
            reasons.append(info[2])

            if train and len(agent.memory) >= UPDATE_EVERY_STEPS:
                stats = agent.learn()
                if stats:
                    for k, v in stats.items():
                        writer.add_scalar(f"Loss/{k}", v, timestep)

            if train and timestep // int(action_std_decay_freq) > last_decay:
                last_decay = timestep // int(action_std_decay_freq)
                agent.decay_action_std(action_std_decay_rate, min_action_std)

            writer.add_scalar("Episode/reward", ep_reward, episode)
            writer.add_scalar("Episode/length", steps, episode)
            writer.add_scalar("Episode/distance_covered", info[0], episode)
            writer.add_scalar("Episode/center_deviation", info[1], episode)
            writer.add_scalar("Episode/avg_reward_last_20", float(np.mean(scores[-20:])), episode)
            recent = reasons[-20:]
            for r in end_reasons:
                writer.add_scalar(f"EndReason/{r}_last_20", recent.count(r) / len(recent), episode)

            print(f"Episode: {episode}, Timestep: {timestep}, Reward: {ep_reward:.2f}, "
                  f"End: {info[2]}, Avg(20): {np.mean(scores[-20:]):.2f}, Time: {(datetime.now() - t1).total_seconds():.1f}s")

            if train and episode % SAVE_EVERY_EPISODES == 0:
                agent.save(timestep=timestep, episode=episode)
    finally:
        if train:
            agent.save(timestep=timestep, episode=episode)
        writer.close()


if __name__ == "__main__":
    try:
        runner()
    except KeyboardInterrupt:
        sys.exit()
    finally:
        print('\nExit')
