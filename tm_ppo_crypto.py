# import warnings
# warnings.filterwarnings("ignore")

# import pandas as pd
# import numpy as np
# import datetime, torch, sys, os, json
# from stable_baselines3.common.logger import configure
# from stable_baselines3.common.utils import set_random_seed
# from stable_baselines3 import PPO

# sys.path.append("../FinRL-Library")

# from finrl.meta.preprocessor.yahoodownloader import YahooDownloader
# from finrl.meta.preprocessor.preprocessors import FeatureEngineer, data_split
# from env.marginEnv import MarginTradingEnv
# from env.agent import DRLAgent
# from finrl.plot import backtest_stats
# from finrl.main import check_and_make_directories
# from finrl.config import DATA_SAVE_DIR, TRAINED_MODEL_DIR, TENSORBOARD_LOG_DIR, RESULTS_DIR, INDICATORS

# # ======================
# # Folder & Random Seed
# # ======================
# now = datetime.datetime.now().strftime('%Y%m%d-%Hh%M')
# RESULTS_DIR = RESULTS_DIR + "/" + now + "/crypto_ppo_top5"
# TENSORBOARD_LOG_DIR  = TENSORBOARD_LOG_DIR + "/" + now
# TRAINED_MODEL_DIR = TRAINED_MODEL_DIR + "/" + now

# check_and_make_directories([DATA_SAVE_DIR, RESULTS_DIR])

# seed = 42
# set_random_seed(seed)

# # ======================
# # TOP 5 CRYPTOS (Yahoo Finance symbols)
# # ======================
# CRYPTO_LIST = ['BTC-USD', 'ETH-USD', 'BNB-USD', 'XRP-USD', 'SOL-USD']

# TRAIN_START_DATE = '2018-01-01'
# TRAIN_END_DATE   = '2022-12-31'
# TEST_START_DATE  = '2023-01-01'
# TEST_END_DATE    = '2024-12-31'

# os.makedirs('./datasets_crypto', exist_ok=True)

# if os.path.exists('./datasets_crypto/data_crypto_top5.csv'):
#     processed = pd.read_csv('./datasets_crypto/data_crypto_top5.csv', index_col=0)
# else:
#     print("Downloading crypto data from Yahoo Finance...")
#     df = YahooDownloader(
#         start_date=TRAIN_START_DATE,
#         end_date=TEST_END_DATE,
#         ticker_list=CRYPTO_LIST
#     ).fetch_data()

#     df.sort_values(['date', 'tic'], inplace=True)

#     # No VIX, no turbulence for crypto
#     fe = FeatureEngineer(
#         use_technical_indicator=True,
#         tech_indicator_list=INDICATORS,
#         use_vix=False,
#         use_turbulence=False,
#         user_defined_feature=False
#     )

#     processed = fe.preprocess_data(df)
#     processed.fillna(0, inplace=True)
#     processed.replace(np.inf, 0, inplace=True)
#     processed.to_csv('./datasets_crypto/data_crypto_top5.csv')

# train = data_split(processed, TRAIN_START_DATE, TRAIN_END_DATE)
# test  = data_split(processed, TEST_START_DATE, TEST_END_DATE)
# # Ensure no turbulence and no vix exist
# remove_cols = ['turbulence', 'vix']
# processed = processed.drop(columns=[c for c in remove_cols if c in processed.columns], errors='ignore')

# print("CRYPTO (Top 5) Data Loaded Successfully")
# print("Train shape:", train.shape)
# print("Test shape :", test.shape)

# # ======================
# # Environment Setup
# # ======================
# stock_dimension = len(train.tic.unique())
# # state_space = stock_dimension * (len(INDICATORS) + 2) + 2
# # 1 cash balance, 1 margin used, positions & technicals
# state_space = 1 + 1 + stock_dimension * (1 + len(INDICATORS))
# print("Updated State Space:", state_space)

# print(f"Crypto Count: {stock_dimension}, State Space: {state_space}")

# buy_cost_list  = [0.001] * stock_dimension
# sell_cost_list = [0.001] * stock_dimension
# num_stock_shares = [0] * stock_dimension

# # ---- PROBE the environment to discover actual state dimension ----
# probe_env = MarginTradingEnv(
#     df=train,
#     hmax=10,
#     initial_amount=100000,
#     num_stock_shares=[0]*stock_dimension,
#     buy_cost_pct=[0.001]*stock_dimension,
#     sell_cost_pct=[0.001]*stock_dimension,
#     state_space=1,   # temporary
#     stock_dim=stock_dimension,
#     tech_indicator_list=INDICATORS,
#     action_space=stock_dimension,
#     reward_scaling=1e-4
# )

# probe_obs, _ = probe_env.reset()
# real_state_space = len(probe_obs)

# print("✔ Real State Space Detected:", real_state_space)


# env_kwargs = {
#     "hmax": 10,                     # max units per trade
#     "initial_amount": 100000,       # starting capital
#     "num_stock_shares": num_stock_shares,
#     "buy_cost_pct": buy_cost_list,
#     "sell_cost_pct": sell_cost_list,
#     "state_space": real_state_space,
#     "stock_dim": stock_dimension,
#     "tech_indicator_list": INDICATORS,
#     "action_space": stock_dimension * 2,  # PPO continuous trading per asset

#     "reward_scaling": 1e-4,
# }

# e_train_gym = MarginTradingEnv(df=train, **env_kwargs)
# env_train, _ = e_train_gym.get_sb_env()

# # ======================
# # PPO Model Config
# # ======================
# model_parameters = {
#     "n_steps": 2048,
#     "ent_coef": 0.01,
#     "learning_rate": 0.0003,
#     "gamma": 0.99,
# }

# print("PPO Training Parameters:", model_parameters)

# agent = DRLAgent(env=env_train)
# model_ppo = agent.get_model(
#     "ppo",
#     model_kwargs=model_parameters,
#     seed=seed,
#     tensorboard_log=TENSORBOARD_LOG_DIR
# )

# tmp_path = RESULTS_DIR
# new_logger = configure(tmp_path, ["stdout", "csv", "tensorboard"])
# model_ppo.set_logger(new_logger)

# # ======================
# # TRAIN
# # ======================
# TOTAL_TIMESTEPS = 200000
# print(f"🚀 Starting PPO training on Top 5 Crypto for {TOTAL_TIMESTEPS} timesteps...")
# trained_model = agent.train_model(
#     model=model_ppo,
#     tb_log_name='ppo_crypto_top5',
#     total_timesteps=TOTAL_TIMESTEPS
# )
# trained_model.save(TRAINED_MODEL_DIR + "/ppo_crypto_top5.pth")
# print("Model saved at:", TRAINED_MODEL_DIR + "/ppo_crypto_top5.pth")

# # ======================
# # TEST
# # ======================
# print("Evaluating PPO on TEST period (out-of-sample)...")
# e_test_gym = MarginTradingEnv(df=test, **env_kwargs)
# test_account_value, test_actions, test_states = DRLAgent.DRL_prediction(
#     model=trained_model,
#     environment=e_test_gym
# )

# test_actions.to_csv(RESULTS_DIR + "/test_actions.csv")
# test_states.to_csv(RESULTS_DIR + "/test_states.csv")
# test_account_value.to_csv(RESULTS_DIR + "/test_account_value.csv")

# perf_stats = pd.DataFrame(backtest_stats(test_account_value))
# perf_stats.columns = ['Value']
# perf_stats.to_csv(RESULTS_DIR + "/perf_stats_test.csv")

# print("\nPERFORMANCE STATS (TEST):")
# print(perf_stats)

# print("\n CRYPTO PPO (Top 5) TRADING COMPLETE!")

# tm_ppo_crypto_long.py
# import warnings
# warnings.filterwarnings("ignore")

# import os
# import datetime
# import numpy as np
# import pandas as pd
# import sys
# import json
# from stable_baselines3 import PPO
# from stable_baselines3.common.logger import configure
# from stable_baselines3.common.utils import set_random_seed

# sys.path.append("../FinRL-Library")

# from finrl.meta.preprocessor.yahoodownloader import YahooDownloader
# from finrl.meta.preprocessor.preprocessors import FeatureEngineer, data_split
# from env.marginEnv import MarginTradingEnv
# from env.agent import DRLAgent
# from finrl.plot import backtest_stats
# from finrl.main import check_and_make_directories
# from finrl.config import DATA_SAVE_DIR, TRAINED_MODEL_DIR, TENSORBOARD_LOG_DIR, RESULTS_DIR, INDICATORS

# # -------------------------
# # 0. Setup folders + seed
# # -------------------------
# now = datetime.datetime.now().strftime('%Y%m%d-%Hh%M')
# RESULTS_DIR = RESULTS_DIR + "/" + now + "/crypto_ppo_long"
# TENSORBOARD_LOG_DIR  = TENSORBOARD_LOG_DIR + "/" + now
# TRAINED_MODEL_DIR = TRAINED_MODEL_DIR + "/" + now
# check_and_make_directories([DATA_SAVE_DIR, RESULTS_DIR, TRAINED_MODEL_DIR])

# seed = 42
# set_random_seed(seed)
# np.random.seed(seed)

# # -------------------------
# # 1. Crypto symbols & dates
# # -------------------------
# CRYPTO_LIST = ['BTC-USD', 'ETH-USD', 'BNB-USD', 'XRP-USD', 'SOL-USD']

# TRAIN_START_DATE = '2018-01-01'
# TRAIN_END_DATE   = '2022-12-31'
# TEST_START_DATE  = '2023-01-01'
# TEST_END_DATE    = '2024-12-31'

# os.makedirs('./datasets_crypto', exist_ok=True)
# data_path = './datasets_crypto/data_crypto_top5_long.csv'

# if os.path.exists(data_path):
#     processed = pd.read_csv(data_path, index_col=0)
# else:
#     print("📥 Downloading crypto data from Yahoo Finance...")
#     df = YahooDownloader(
#         start_date=TRAIN_START_DATE,
#         end_date=TEST_END_DATE,
#         ticker_list=CRYPTO_LIST
#     ).fetch_data()
#     df.sort_values(['date', 'tic'], inplace=True)

#     fe = FeatureEngineer(
#         use_technical_indicator=True,
#         tech_indicator_list=INDICATORS,
#         use_vix=False,
#         use_turbulence=False,
#         user_defined_feature=False
#     )
#     processed = fe.preprocess_data(df)
#     processed.replace([np.inf, -np.inf], 0, inplace=True)
#     processed.fillna(0, inplace=True)
#     processed.to_csv(data_path)

# train = data_split(processed, TRAIN_START_DATE, TRAIN_END_DATE)
# test  = data_split(processed, TEST_START_DATE, TEST_END_DATE)

# print("✅ Data loaded")
# print("Train shape:", train.shape)
# print("Test shape :", test.shape)

# # -------------------------
# # 2. detect real state space (probe env)
# # -------------------------
# stock_dimension = len(train.tic.unique())
# print("Crypto Count:", stock_dimension)

# # Probe environment (temporary) to detect observation length
# probe = MarginTradingEnv(
#     df=train,
#     hmax=10,
#     initial_amount=100000,
#     num_stock_shares=[0]*stock_dimension,
#     buy_cost_pct=[0.001]*stock_dimension,
#     sell_cost_pct=[0.001]*stock_dimension,
#     state_space=1,
#     stock_dim=stock_dimension,
#     tech_indicator_list=INDICATORS,
#     action_space=stock_dimension,  # probe single-sided
#     reward_scaling=1e-4,
# )

# obs, _ = probe.reset()
# obs = np.array(obs).flatten()
# real_state_space = obs.shape[0]
# print("✔ Real State Space:", real_state_space)

# # -------------------------
# # 3. Build final env kwargs (LONG-ONLY)
# # -------------------------
# stock_dimension = len(train.tic.unique())
# print("Crypto Count:", stock_dimension)

# # IMPORTANT: Define share vector BEFORE using it
# num_stock_shares = [0] * stock_dimension
# buy_cost_list  = [0.001] * stock_dimension
# sell_cost_list = [0.001] * stock_dimension

# # Detect real state space
# probe_env = MarginTradingEnv(
#     df=train,
#     hmax=10,
#     initial_amount=100000,
#     num_stock_shares=num_stock_shares,
#     buy_cost_pct=buy_cost_list,
#     sell_cost_pct=sell_cost_list,
#     stock_dim=stock_dimension,
#     tech_indicator_list=INDICATORS,
# )
# probe_obs,_ = probe_env.reset()
# real_state_space = len(probe_obs)
# print("✔ Real State Space:", real_state_space)

# # Environment kwargs
# env_kwargs = {
#     "hmax": 10,
#     "initial_amount": 100000,
#     "num_stock_shares": num_stock_shares,
#     "buy_cost_pct": buy_cost_list,
#     "sell_cost_pct": sell_cost_list,
#     "stock_dim": stock_dimension,
#     "tech_indicator_list": INDICATORS,
#     "reward_scaling": 1e-4,
# }
# e_train_gym = MarginTradingEnv(df=train, **env_kwargs)
# env_train, _ = e_train_gym.get_sb_env()


# # -------------------------
# # 4. PPO hyperparameters (stable baseline)
# # -------------------------
# policy_kwargs = dict(
#     # Small policy net; using default MlpPolicy but with smaller init std below
#     ortho_init=False
# )

# model_parameters = {
#     "n_steps": 1024,            # smaller rollout for stability
#     "ent_coef": 0.0,            # encourage less exploration noise in volatile markets
#     "learning_rate": 1e-4,     # smaller LR
#     "gamma": 0.99,
# }

# print("PPO parameters:", model_parameters)

# agent = DRLAgent(env=env_train)
# model_ppo = agent.get_model(
#     "ppo",
#     policy_kwargs=policy_kwargs,
#     model_kwargs=model_parameters,
#     seed=seed,
#     tensorboard_log=TENSORBOARD_LOG_DIR
# )

# # adjust logger
# tmp_path = RESULTS_DIR
# new_logger = configure(tmp_path, ["stdout", "csv", "tensorboard"])
# model_ppo.set_logger(new_logger)

# # safety - apply action clipping wrapper inside env (env already clips in code patch below)
# # -------------------------
# # 5. Training
# # -------------------------
# TOTAL_TIMESTEPS = 150_000    # start smaller — you can increase after verifying behavior
# print(f"🚀 Starting PPO (long-only) training for {TOTAL_TIMESTEPS} timesteps...")
# trained_model = agent.train_model(
#     model=model_ppo,
#     tb_log_name='ppo_crypto_long',
#     total_timesteps=TOTAL_TIMESTEPS
# )
# trained_model.save(TRAINED_MODEL_DIR + "/ppo_crypto_long.pth")
# print("Model saved at:", TRAINED_MODEL_DIR + "/ppo_crypto_long.pth")

# # -------------------------
# # 6. Test / backtest
# # -------------------------
# print("Evaluating on TEST set...")
# e_test_gym = MarginTradingEnv(df=test, **env_kwargs)
# test_account_value, test_actions, test_states = DRLAgent.DRL_prediction(
#     model=trained_model,
#     environment=e_test_gym,
#     deterministic=True
# )

# test_actions.to_csv(RESULTS_DIR + "/test_actions.csv")
# test_states.to_csv(RESULTS_DIR + "/test_states.csv")
# test_account_value.to_csv(RESULTS_DIR + "/test_account_value.csv")
# perf_stats = pd.DataFrame(backtest_stats(test_account_value))
# perf_stats.columns = ['Value']
# perf_stats.to_csv(RESULTS_DIR + "/perf_stats_test.csv")

# print("\nPERFORMANCE (TEST):")
# print(perf_stats)
# print("\n✅ PPO long-only pipeline complete. Results in:", RESULTS_DIR)
import warnings
warnings.filterwarnings("ignore")

import os
import datetime
import numpy as np
import pandas as pd
import sys
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.utils import set_random_seed

sys.path.append("../FinRL-Library")

from finrl.meta.preprocessor.yahoodownloader import YahooDownloader
from finrl.meta.preprocessor.preprocessors import FeatureEngineer, data_split
from env.marginEnv import MarginTradingEnv
from env.agent import DRLAgent
from finrl.plot import backtest_stats
from finrl.main import check_and_make_directories
from finrl.config import (
    DATA_SAVE_DIR, TRAINED_MODEL_DIR, 
    TENSORBOARD_LOG_DIR, RESULTS_DIR, INDICATORS
)

# -----------------------------------------
# 0. Setup folders & seed
# -----------------------------------------
now = datetime.datetime.now().strftime('%Y%m%d-%Hh%M')
RESULTS_DIR = f"{RESULTS_DIR}/{now}/crypto_ppo_full"
TENSORBOARD_LOG_DIR = f"{TENSORBOARD_LOG_DIR}/{now}"
TRAINED_MODEL_DIR = f"{TRAINED_MODEL_DIR}/{now}"
check_and_make_directories([DATA_SAVE_DIR, RESULTS_DIR, TRAINED_MODEL_DIR])

seed = 42
set_random_seed(seed)
np.random.seed(seed)

# -----------------------------------------
# 1. Crypto list & custom dataset split
# -----------------------------------------
CRYPTO_LIST = ["BTC-USD", "ETH-USD", "BNB-USD", "XRP-USD", "SOL-USD"]

TRAIN_START = "2000-01-01"
TRAIN_END   = "2020-12-31"

TEST_START  = "2021-01-01"
TEST_END    = "2022-12-31"

TRADE_START = "2023-01-01"
TRADE_END   = "2024-12-31"

os.makedirs("./datasets_crypto", exist_ok=True)
data_path = "./datasets_crypto/crypto_full_dataset.csv"

# -----------------------------------------
# 2. Load or download data
# -----------------------------------------
if os.path.exists(data_path):
    processed = pd.read_csv(data_path, index_col=0)
else:
    print("📥 Downloading crypto data...")

    df = YahooDownloader(
        start_date=TRAIN_START,
        end_date=TRADE_END,
        ticker_list=CRYPTO_LIST
    ).fetch_data()

    df.sort_values(["date", "tic"], inplace=True)

    fe = FeatureEngineer(
        use_technical_indicator=True,
        tech_indicator_list=INDICATORS,
        use_vix=False,
        use_turbulence=False,
    )

    processed = fe.preprocess_data(df)
    processed.replace([np.inf, -np.inf], 0, inplace=True)
    processed.fillna(0, inplace=True)
    processed.to_csv(data_path)

print("✔ Crypto dataset loaded.")

# -----------------------------------------
# 3. Split into train, test, trade sets
# -----------------------------------------
train = data_split(processed, TRAIN_START, TRAIN_END)
test  = data_split(processed, TEST_START, TEST_END)
trade = data_split(processed, TRADE_START, TRADE_END)

print("Train:", train.shape)
print("Test :", test.shape)
print("Trade:", trade.shape)

# -----------------------------------------
# 4. Detect state space with a probe environment
# -----------------------------------------
stock_dim = len(train.tic.unique())
num_stock_shares = [0] * stock_dim

probe_env = MarginTradingEnv(
    df=train,
    hmax=10,
    initial_amount=100000,
    num_stock_shares=num_stock_shares,
    buy_cost_pct=[0.001]*stock_dim,
    sell_cost_pct=[0.001]*stock_dim,
    stock_dim=stock_dim,
    tech_indicator_list=INDICATORS,
)

probe_obs, _ = probe_env.reset()
state_dim = len(probe_obs)
print("✔ Detected State Space:", state_dim)

# -----------------------------------------
# 5. Build final env kwargs (long-only)
# -----------------------------------------
env_kwargs = {
    "hmax": 10,
    "initial_amount": 100000,
    "num_stock_shares": num_stock_shares,
    "buy_cost_pct": [0.001]*stock_dim,
    "sell_cost_pct": [0.001]*stock_dim,
    "stock_dim": stock_dim,
    "tech_indicator_list": INDICATORS,
    "reward_scaling": 1e-3,   # STRONGER reward
}

# TRAIN environment
e_train_gym = MarginTradingEnv(df=train, **env_kwargs)
env_train, _ = e_train_gym.get_sb_env()

# -----------------------------------------
# 6. PPO Training Parameters
# -----------------------------------------
model_kwargs = dict(
    n_steps=1024,
    learning_rate=1e-4,
    ent_coef=0.0,
    gamma=0.99,
)

print("PPO parameters:", model_kwargs)

agent = DRLAgent(env=env_train)
model = agent.get_model(
    "ppo",
    model_kwargs=model_kwargs,
    seed=seed,
    tensorboard_log=TENSORBOARD_LOG_DIR
)

new_logger = configure(RESULTS_DIR, ["stdout", "csv", "tensorboard"])
model.set_logger(new_logger)

# -----------------------------------------
# 7. Train PPO
# -----------------------------------------
TOTAL_TIMESTEPS = 150_000
print(f"🚀 Training PPO for {TOTAL_TIMESTEPS} timesteps...")

trained_model = agent.train_model(
    model=model,
    tb_log_name="ppo_crypto",
    total_timesteps=TOTAL_TIMESTEPS
)

trained_model.save(f"{TRAINED_MODEL_DIR}/ppo_crypto.pth")
print("✔ Model saved.")

# -----------------------------------------
# 8. Evaluate on TEST dataset
# -----------------------------------------
print("\n📊 Evaluating on TEST (2022)...")
e_test_gym = MarginTradingEnv(df=test, **env_kwargs)
test_val, test_actions, test_states = DRLAgent.DRL_prediction(
    model=trained_model,
    environment=e_test_gym,
    deterministic=True
)

test_val.to_csv(f"{RESULTS_DIR}/test_account_value.csv")
test_actions.to_csv(f"{RESULTS_DIR}/test_actions.csv")
test_states.to_csv(f"{RESULTS_DIR}/test_states.csv")

# -----------------------------------------
# 9. Final TRADE evaluation (2023–2024)
# -----------------------------------------
print("\n📈 Running final TRADING simulation on future unseen data...")
e_trade_gym = MarginTradingEnv(df=trade, **env_kwargs)

trade_val, trade_actions, trade_states = DRLAgent.DRL_prediction(
    model=trained_model,
    environment=e_trade_gym,
    deterministic=True
)

trade_val.to_csv(f"{RESULTS_DIR}/trade_account_value.csv")
trade_actions.to_csv(f"{RESULTS_DIR}/trade_actions.csv")
trade_states.to_csv(f"{RESULTS_DIR}/trade_states.csv")

# Stats
perf_stats = pd.DataFrame(backtest_stats(trade_val))
perf_stats.columns = ["Value"]
perf_stats.to_csv(f"{RESULTS_DIR}/perf_stats_trade.csv")

print("\n🎯 TRADE PERFORMANCE:")
print(perf_stats)
print("\n✔ COMPLETE. All results saved in:", RESULTS_DIR)
