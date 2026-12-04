"""

    All the much needed hyper-parameters needed for the algorithm implementation. 

"""

MODEL_LOAD = False
SEED = 0
BATCH_SIZE = 1
IM_WIDTH = 160
IM_HEIGHT = 80
GAMMA = 0.99
MEMORY_SIZE = 5000
EPISODES = 1000

#VAE Bottleneck
LATENT_DIM = 128

#Dueling DQN (hyper)parameters
DQN_LEARNING_RATE = 0.0001
EPSILON = 1.00
EPSILON_END = 0.05
EPSILON_DECREMENT = 0.00001

REPLACE_NETWORK = 5
DQN_CHECKPOINT_DIR = 'preTrained_models/ddqn'
MODEL_ONLINE = 'carla_dueling_dqn_online.pth'
MODEL_TARGET = 'carla_dueling_dqn_target.pth'


#Proximal Policy Optimization (hyper)parameters
EPISODE_LENGTH = 7500
TOTAL_TIMESTEPS = 2e6
ACTION_STD_INIT = 0.2
TEST_TIMESTEPS = 5e4
PPO_LEARNING_RATE_ACTOR = 3e-4
PPO_LEARNING_RATE_CRITIC = 3e-4
PPO_CHECKPOINT_DIR = 'checkpoints/PPO_LTC/'
POLICY_CLIP = 0.2

#LTC actor / PPO update (hyper)parameters
LTC_UNITS = 100
PPO_EPOCHS = 7
PPO_SEQ_LEN = 16
PPO_MINIBATCH_SEQS = 64
SAVE_EVERY_EPISODES = 10