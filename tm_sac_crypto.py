import warnings
warnings.filterwarnings("ignore")

import os
import datetime
import numpy as np
import pandas as pd
import sys
from stable_baselines3 import SAC
from stable_baselines3.common.logger import configure
from stable_baselines3.common.utils import set_random_seed

sys.path.append("../FinRL-Library")

from finrl.meta.preprocessor.yahoodownloader import YahooDownloader
from finrl.meta.preprocessor.preprocessors import FeatureEngineer, data_split
from env.marginEnv import MarginTradingEnv
from env.agent import DRLAgent
from finrl.plot import backtest_stats
from finrl.main import check_and_make_directories
from finrl.config import DATA_SAVE_DIR, TRAINED_MODEL_DIR, TENSORBOARD_LOG_DIR, RESULTS_DIR, INDICATORS


# =========================================
# 0. Folders and Seed
# =========================================
now = datetime.datetime.now().strftime('%Y%m%d-%Hh%M')
RESULTS_DIR = RESULTS_DIR + "/" + now + "/crypto_sac"
TENSORBOARD_LOG_DIR = TENSORBOARD_LOG_DIR + "/" + now
TRAINED_MODEL_DIR = TRAINED_MODEL_DIR + "/" + now

check_and_make_directories([DATA_SAVE_DIR, RESULTS_DIR, TRAINED_MODEL_DIR])
seed = 42
set_random_seed(seed)
np.random.seed(seed)


# =========================================
# 1. Crypto list + dates
# =========================================
CRYPTO_LIST = ['BTC-USD', 'ETH-USD', 'BNB-USD', 'XRP-USD', 'SOL-USD']

TRAIN_START_DATE = '2008-01-01'
TRAIN_END_DATE   = '2020-12-31'

TEST_START_DATE  = '2021-01-01'
TEST_END_DATE    = '2022-12-31'

TRADE_START_DATE = '2023-01-01'
TRADE_END_DATE   = '2024-12-31'

DATA_PATH = "./datasets_crypto/data_crypto_sac_full.csv"
os.makedirs("./datasets_crypto", exist_ok=True)


# =========================================
# 2. Load or preprocess data
# =========================================
if os.path.exists(DATA_PATH):
    processed = pd.read_csv(DATA_PATH, index_col=0)
else:
    print("📥 Downloading crypto data...")
    df = YahooDownloader(
        start_date=TRAIN_START_DATE,
        end_date=TRADE_END_DATE,
        ticker_list=CRYPTO_LIST
    ).fetch_data()

    df.sort_values(["date", "tic"], inplace=True)

    fe = FeatureEngineer(
        use_technical_indicator=True,
        tech_indicator_list=INDICATORS,
        use_vix=False,
        use_turbulence=False,
        user_defined_feature=False,
    )

    processed = fe.preprocess_data(df)
    processed.replace([np.inf, -np.inf], 0, inplace=True)
    processed.fillna(0, inplace=True)

    processed.to_csv(DATA_PATH)

train = data_split(processed, TRAIN_START_DATE, TRAIN_END_DATE)
test  = data_split(processed, TEST_START_DATE, TEST_END_DATE)
trade = data_split(processed, TRADE_START_DATE, TRADE_END_DATE)

print("✔ Data Loaded")
print("Train:", train.shape)
print("Test :", test.shape)
print("Trade:", trade.shape)


# =========================================
# 3. Build Environment
# =========================================
stock_dim = len(train.tic.unique())
num_stock_shares = [0] * stock_dim

env_kwargs = {
    "hmax": 10,
    "initial_amount": 100000,
    "num_stock_shares": num_stock_shares,
    "buy_cost_pct": [0.001] * stock_dim,
    "sell_cost_pct": [0.001] * stock_dim,
    "stock_dim": stock_dim,
    "tech_indicator_list": INDICATORS,
    "reward_scaling": 1e-4,
}

# Detect state dimension
probe_env = MarginTradingEnv(df=train, **env_kwargs)
probe_obs, _ = probe_env.reset()
state_dim = len(probe_obs)
print("✔ Detected State Space:", state_dim)

env_train, _ = probe_env.get_sb_env()


# =========================================
# 4. SAC Hyperparameters
# =========================================
model_kwargs = {
    "learning_rate": 3e-4,
    "batch_size": 256,
    "buffer_size": 100000,
    "tau": 0.02,
    "gamma": 0.99,
    "train_freq": (1, "step"),
}

agent = DRLAgent(env=env_train)

model_sac = agent.get_model(
    model_name="sac",
    model_kwargs=model_kwargs,
    seed=seed,
    tensorboard_log=TENSORBOARD_LOG_DIR
)

new_logger = configure(RESULTS_DIR, ["stdout", "csv", "tensorboard"])
model_sac.set_logger(new_logger)


# =========================================
# 5. TRAINING
# =========================================
TOTAL_TIMESTEPS = 200_000
print(f"🚀 Training SAC for {TOTAL_TIMESTEPS} timesteps...")

trained_sac = agent.train_model(
    model=model_sac,
    tb_log_name="sac_crypto",
    total_timesteps=TOTAL_TIMESTEPS,
)

trained_sac.save(TRAINED_MODEL_DIR + "/sac_crypto.pth")
print("💾 Model saved:", TRAINED_MODEL_DIR + "/sac_crypto.pth")


# =========================================
# 6. TEST EVALUATION
# =========================================
print("\n🧪 Running SAC on TEST…")

e_test = MarginTradingEnv(df=test, **env_kwargs)
test_val, test_actions, test_states = DRLAgent.DRL_prediction(
    model=trained_sac, environment=e_test
)

test_val.to_csv(RESULTS_DIR + "/test_account_value.csv")
test_actions.to_csv(RESULTS_DIR + "/test_actions.csv")
test_states.to_csv(RESULTS_DIR + "/test_states.csv")

test_perf = pd.DataFrame(backtest_stats(test_val))
test_perf.to_csv(RESULTS_DIR + "/test_perf_stats.csv")

print(test_perf)



# =========================================
# 7. TRADE (OUT-OF-SAMPLE FINAL LIVE SIMULATION)
# =========================================
print("\n📈 Running SAC on TRADE period…")

e_trade = MarginTradingEnv(df=trade, **env_kwargs)
trade_val, trade_actions, trade_states = DRLAgent.DRL_prediction(
    model=trained_sac, environment=e_trade
)

trade_val.to_csv(RESULTS_DIR + "/trade_account_value.csv")
trade_actions.to_csv(RESULTS_DIR + "/trade_actions.csv")
trade_states.to_csv(RESULTS_DIR + "/trade_states.csv")

trade_perf = pd.DataFrame(backtest_stats(trade_val))
trade_perf.to_csv(RESULTS_DIR + "/trade_perf_stats.csv")

print(trade_perf)

print("\n🎯 SAC Complete. Results stored at:", RESULTS_DIR)
