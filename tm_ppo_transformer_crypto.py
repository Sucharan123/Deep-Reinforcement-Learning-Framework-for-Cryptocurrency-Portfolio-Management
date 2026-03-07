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
from finrl.plot import backtest_stats
from finrl.main import check_and_make_directories
from finrl.config import (
    DATA_SAVE_DIR,
    TRAINED_MODEL_DIR,
    TENSORBOARD_LOG_DIR,
    RESULTS_DIR,
    INDICATORS,
)
from env.marginEnv import MarginTradingEnv
from env.agent import DRLAgent

from transformer_features import TransformerFeaturesExtractor


# ======================
# 1. FOLDERS & SEED
# ======================
now = datetime.datetime.now().strftime('%Y%m%d-%Hh%M')
RESULTS_DIR = RESULTS_DIR + "/" + now + "/crypto_ppo_transformer"
TENSORBOARD_LOG_DIR = TENSORBOARD_LOG_DIR + "/" + now
TRAINED_MODEL_DIR = TRAINED_MODEL_DIR + "/" + now

check_and_make_directories([DATA_SAVE_DIR, RESULTS_DIR])

seed = 42
set_random_seed(seed)

# ======================
# 2. CRYPTO CONFIG
# ======================
CRYPTO_LIST = ["BTC-USD", "ETH-USD", "BNB-USD", "XRP-USD", "SOL-USD"]

TRAIN_START_DATE = "2018-01-01"
TRAIN_END_DATE   = "2022-12-31"
TEST_START_DATE  = "2023-01-01"
TEST_END_DATE    = "2024-12-31"

os.makedirs("./datasets_crypto", exist_ok=True)
data_path = "./datasets_crypto/data_crypto_top5_transformer.csv"

if os.path.exists(data_path):
    processed = pd.read_csv(data_path, index_col=0)
else:
    print("📥 Downloading crypto data from Yahoo Finance...")
    df = YahooDownloader(
        start_date=TRAIN_START_DATE,
        end_date=TEST_END_DATE,
        ticker_list=CRYPTO_LIST,
    ).fetch_data()

    print("Shape of DataFrame: ", df.shape)

    fe = FeatureEngineer(
        use_technical_indicator=True,
        tech_indicator_list=INDICATORS,
        use_vix=False,
        use_turbulence=False,
        user_defined_feature=False,
    )

    processed = fe.preprocess_data(df)
    print("Successfully added technical indicators")

    # Clean & save
    processed = processed.replace([np.inf, -np.inf], 0)
    processed = processed.fillna(0)
    processed.to_csv(data_path)

train = data_split(processed, TRAIN_START_DATE, TRAIN_END_DATE)
test  = data_split(processed, TEST_START_DATE, TEST_END_DATE)

print("✅ CRYPTO (Top 5) Data Loaded Successfully")
print("Train shape:", train.shape)
print("Test shape :", test.shape)
print("Tickers in train:", train.tic.unique())

# ======================
# 3. ENVIRONMENT SETUP
# ======================
# ======================
# 3. ENVIRONMENT SETUP
# ======================
stock_dimension = len(train.tic.unique())
print("Crypto Count:", stock_dimension)

buy_cost_list = sell_cost_list = [0.001] * stock_dimension
num_stock_shares = [0] * stock_dimension

# === Find real state space ===
probe_env = MarginTradingEnv(
    df=train,
    hmax=5,
    initial_amount=100000,
    num_stock_shares=num_stock_shares,
    buy_cost_pct=buy_cost_list,
    sell_cost_pct=sell_cost_list,
    stock_dim=stock_dimension,
    tech_indicator_list=INDICATORS,
    action_space=2 * stock_dimension,
    reward_scaling=1e-4,
    state_space=1
)

probe_obs, _ = probe_env.reset()
probe_obs = np.array(probe_obs).flatten()
real_state_space = probe_obs.shape[0]

print(f"✔ Real State Space: {real_state_space}")

# === Final ENV kwargs ===
env_kwargs = {
    "hmax": 5,
    "initial_amount": 100000,
    "num_stock_shares": num_stock_shares,
    "buy_cost_pct": buy_cost_list,
    "sell_cost_pct": sell_cost_list,
    "stock_dim": stock_dimension,
    "tech_indicator_list": INDICATORS,
    "action_space": stock_dimension * 2,  # FIXED
    "reward_scaling": 1e-4,
    "state_space": real_state_space
}

e_train_gym = MarginTradingEnv(df=train, **env_kwargs)
env_train, _ = e_train_gym.get_sb_env()

n_assets = stock_dimension
obs_dim = real_state_space
print(f"n_assets={n_assets}, obs_dim={obs_dim}")

# ======================
# 4. PPO + TRANSFORMER POLICY
# ======================
policy_kwargs = dict(
    features_extractor_class=TransformerFeaturesExtractor,
    features_extractor_kwargs=dict(
        n_assets=n_assets,
        d_model=64,
        n_heads=4,
        num_layers=2,
    ),
    net_arch=[128, 128],
    log_std_init=-3,   # smaller initial std -> smaller actions
)

model = PPO(
    "MlpPolicy",
    env_train,
    policy_kwargs=policy_kwargs,
    learning_rate=1e-5,        # much lower LR
    n_steps=1024,              # reduce steps so updates are more frequent/stable
    batch_size=128,
    gamma=0.99,
    ent_coef=0.0,
    clip_range=0.2,
    max_grad_norm=0.5,         # clip gradients
    vf_coef=0.5,
    verbose=1,
    tensorboard_log=TENSORBOARD_LOG_DIR,
)

tmp_path = RESULTS_DIR
new_logger = configure(tmp_path, ["stdout", "csv", "tensorboard"])
model.set_logger(new_logger)

TOTAL_TIMESTEPS = 300_000
print(f"🚀 Starting PPO-Transformer training for {TOTAL_TIMESTEPS} timesteps...")
model.learn(total_timesteps=TOTAL_TIMESTEPS, tb_log_name="ppo_transformer_crypto")
model.save(TRAINED_MODEL_DIR + "/ppo_transformer_crypto.pth")
print("✅ Model saved at:", TRAINED_MODEL_DIR + "/ppo_transformer_crypto.pth")

# ======================
# 5. TEST / EVALUATION
# ======================
print("🧪 Evaluating PPO-Transformer on TEST period...")
e_test_gym = MarginTradingEnv(df=test, **env_kwargs)

test_account_value, test_actions, test_states = DRLAgent.DRL_prediction(
    model=model,
    environment=e_test_gym,
)

test_actions.to_csv(RESULTS_DIR + "/test_actions.csv")
test_states.to_csv(RESULTS_DIR + "/test_states.csv")
test_account_value.to_csv(RESULTS_DIR + "/test_account_value.csv")

perf_stats = pd.DataFrame(backtest_stats(test_account_value))
perf_stats.columns = ["Value"]
perf_stats.to_csv(RESULTS_DIR + "/perf_stats_test.csv")

print("\n📊 PERFORMANCE STATS (TEST):")
print(perf_stats)

print("\n🎯 CRYPTO PPO-Transformer TRADING COMPLETE!")
print("📂 Results saved in:", RESULTS_DIR)
        