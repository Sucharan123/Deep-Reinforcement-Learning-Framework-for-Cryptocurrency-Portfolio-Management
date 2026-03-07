from __future__ import annotations

from typing import List

import gymnasium as gym
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gymnasium import spaces
from gymnasium.utils import seeding
from stable_baselines3.common.vec_env import DummyVecEnv
import math
from datetime import datetime

matplotlib.use("Agg")

class MarginTradingEnv(gym.Env):
    """A stock trading environment for OpenAI gym"""

    metadata = {"render.modes": ["human"]}

    def __init__(
        self,
        df: pd.DataFrame,
        stock_dim: int,
        hmax: int,
        initial_amount: int,
        num_stock_shares: list[int],
        buy_cost_pct: list[float],
        sell_cost_pct: list[float],
        reward_scaling: float,
        state_space: int,
        action_space: int,
        tech_indicator_list: list[str],
        turbulence_threshold=None,
        risk_indicator_col="turbulence",
        make_plots: bool = False,
        print_verbosity=10,
        margin = 2, # can borrow 100% cash from broker
        long_short_ratio = 1, # deposit for long:short = 1:1
        maintenance = 0.4, # maintenance margin
        penalty_sharpe = 0.001,
        day=0,
        initial=True,
        previous_state=[],
        model_name="",
        mode="",
        iteration="",
        partialtrade: bool = False, # allow partial trade when update power
        period = "Day", # can be Day, Week, Month, or Year 
        num_periods = 30,       
    ):
        self.day = day
        self.df = df
        self.stock_dim = stock_dim
        self.hmax = hmax
        self.num_stock_shares = num_stock_shares
        self.initial_amount = initial_amount  # get the initial cash
        self.buy_cost_pct = buy_cost_pct
        self.sell_cost_pct = sell_cost_pct
        self.reward_scaling = reward_scaling
        self.state_space = state_space
        self.action_space = action_space
        self.tech_indicator_list = tech_indicator_list
        self.action_space = spaces.Box(low=-1, high=1, shape=(self.action_space,))
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.state_space,)
        )
        self.data = self.df.loc[self.day, :]
        self.terminal = False
        self.make_plots = make_plots
        self.print_verbosity = print_verbosity
        self.turbulence_threshold = turbulence_threshold
        self.risk_indicator_col = risk_indicator_col
        self.initial = initial
        self.previous_state = previous_state
        self.model_name = model_name
        self.mode = mode
        self.iteration = iteration
        self.margin = margin # 2
        self.long_short_ratio = long_short_ratio # 1
        self.maintenance = maintenance # 0.4
        self.penalty_sharpe = penalty_sharpe
        self.partialtrade = partialtrade 
        self.period = period # Day
        self.num_periods = num_periods # 30
        
        # initalize state
        self.state = self._initiate_margin_state()

        # initialize reward
        self.reward = 0
        self.turbulence = 0
        self.cost = 0
        self.trades = 0
        self.episode = 0
        # memorize all the total balance change
        self.asset_memory = [
            self.initial_amount
            + np.sum(
                np.array(self.num_stock_shares)
                * np.array(self.state[2*3 : 2*3 + self.stock_dim])
            )
        ]  # the initial total asset is calculated by cash + sum (num_share_stock_i * price_stock_i)
        self.rewards_memory = []
        self.actions_memory = []
        self.state_memory = (
            []
        )  # we need sometimes to preserve the state in the middle of trading process
        self.date_memory = [self._get_date()]
        #         self.logger = Logger('results',[CSVOutputFormat])
        # self.reset()
        self._seed()
        
        #Initialize date
        date_info = datetime.strptime(self.df.loc[self.day , "date"].iloc[0,], "%Y-%m-%d")
        self.weekday = date_info.isocalendar().weekday
        self.week = date_info.isocalendar().week
        self.month = date_info.month
        self.year = date_info.isocalendar().year
        self.period_counter = 0

    def _sell_long_stock(self, index, action):
        def _do_sell_long_normal():
            if (
                self.state[index + 2 * self.stock_dim + 2*3] != True
            ):  # check if the stock is able to sell, for simplicity we add it to technical index
                # if self.state[index + 1] > 0: # if we use price<0 to denote a stock is unable to trade in that day, the total asset calculation may be wrong for the price is unreasonable
                # Sell only if the price is > 0 (no missing data on this particular date)
                # perform sell action based on the sign of the action
                if self.state[index + self.stock_dim + 2*3] > 0:
                    # Sell only if current asset is > 0
                    sell_num_shares = min(
                        abs(action), self.state[index + self.stock_dim + 2*3]
                    )
                    sell_amount = (
                        self.state[index + 2*3]
                        * sell_num_shares
                        * (1 - self.sell_cost_pct[index])
                    )
                    
                    # update balance
                    self.state[0] += sell_amount # cash
                    self.state[2] -= self.state[index + 2*3] * sell_num_shares * self.sell_cost_pct[index]
                    self.state[index + self.stock_dim + 2*3] -= sell_num_shares # holding shares
                    self.cost += (
                        self.state[index + 2*3]
                        * sell_num_shares
                        * self.sell_cost_pct[index]
                    )
                    self.trades += 1
                else:
                    sell_num_shares = 0
            else:
                sell_num_shares = 0

            return sell_num_shares

        # perform sell action based on the sign of the action
        if self.turbulence_threshold is not None:
            if self.turbulence >= self.turbulence_threshold:
                if self.state[index + 2*3] > 0:
                    # Sell only if the price is > 0 (no missing data in this particular date)
                    # if turbulence goes over threshold, just clear out all positions
                    if self.state[index + self.stock_dim + 2*3] > 0:
                        # Sell only if current asset is > 0
                        sell_num_shares = self.state[index + self.stock_dim + 2*3]
                        sell_amount = (
                            self.state[index + 2*3]
                            * sell_num_shares
                            * (1 - self.sell_cost_pct[index])
                        )
                       
                        # update balance
                        self.state[0] += sell_amount
                        self.state[2] -= self.state[index + 2*3] * sell_num_shares * self.sell_cost_pct[index]
                        self.state[index + self.stock_dim + 2*3] = 0
                        self.cost += (
                            self.state[index + 2*3]
                            * sell_num_shares
                            * self.sell_cost_pct[index]
                        )
                        self.trades += 1
                    else:
                        sell_num_shares = 0
                else:
                    sell_num_shares = 0
            else:
                sell_num_shares = _do_sell_long_normal()
        else:
            sell_num_shares = _do_sell_long_normal()

        return sell_num_shares

    def _buy_long_stock(self, index, action): 
        def _do_long_buy():
            if (
                self.state[index + 2 * self.stock_dim + 2*3] != True and self._check_long_maintenance()>self.maintenance
            ):  # check if the stock is able to buy
                # if self.state[index + 1] >0:
                # Buy only if the price is > 0 (no missing data in this particular date)
                available_shares = self.state[0] // (
                    self.state[index + 2*3] * (1 + self.buy_cost_pct[index])
                )  # when buying stocks, we should consider the cost of trading when calculating available_amount, otherwise we may have cash<0
                
                # update balance
                buy_num_shares = min(available_shares, action)
                buy_amount = (
                    self.state[index + 2*3]
                    * buy_num_shares
                    * (1 + self.buy_cost_pct[index])
                )
                self.state[0] -= buy_amount
                self.state[2] -= self.state[index + 2*3] * buy_num_shares * self.buy_cost_pct[index]
                self.state[index + self.stock_dim + 2*3] += buy_num_shares
                self.cost += (
                    self.state[index + 2*3] * buy_num_shares * self.buy_cost_pct[index]
                )
                self.trades += 1
            else:
                buy_num_shares = 0

            return buy_num_shares

        # perform buy action based on the sign of the action
        if self.turbulence_threshold is None:
            buy_num_shares = _do_long_buy()
        else:
            if self.turbulence < self.turbulence_threshold:
                buy_num_shares = _do_long_buy()
            else:
                buy_num_shares = 0
                pass

        return buy_num_shares

    def _sell_short_stock(self, index, action):  # expect price down, borrow short
        def _do_short_sell():
            if (
                self.state[index + 2 * self.stock_dim + 2*3] != True and self._check_short_maintenance()>self.maintenance
            ):  # check if the stock is able to buy
                # if self.state[index + 1] >0:
                # sell only if the price is > 0 (no missing data in this particular date)
                available_shares = self.state[3] // self.state[index + 2*3] 
                # when selling short stocks, check current available limit
                
                # update balance
                sell_num_shares = min(available_shares, abs(action))
                sell_amount = (
                    self.state[index + 3*2]
                    * sell_num_shares
                )
                self.state[3] -= sell_amount # limit
                self.state[4] -= sell_amount * self.sell_cost_pct[index] # credit balance
                self.state[5] -= sell_amount * self.sell_cost_pct[index] # equity
                self.state[index + self.stock_dim + 2*3] -= sell_num_shares # holding shares
                self.cost += (
                    self.state[index + 2*3] * sell_num_shares * self.sell_cost_pct[index]
                )
                self.trades += 1
            else:
                sell_num_shares = 0

            return sell_num_shares

        # perform sell action based on the sign of the action
        if self.turbulence_threshold is None:
                sell_num_shares = _do_short_sell()
        else:
            if self.turbulence < self.turbulence_threshold:
                sell_num_shares = _do_short_sell()
            else:
                sell_num_shares = 0
                pass

        return sell_num_shares
    
    def _buy_short_stock(self, index, action): # expect price up
        def _do_buy_short_normal():
            if (
                self.state[index + 2 * self.stock_dim + 2*3] != True
            ):  # check if the stock is able to sell, for simlicity we just add it in techical index
                # if self.state[index + 1] > 0: # if we use price<0 to denote a stock is unable to trade in that day, the total asset calculation may be wrong for the price is unreasonable
                # buy only if the price is > 0 (no missing data in this particular date)
                # perform buy action based on the sign of the action
                if self.state[index + self.stock_dim + 2*3] < 0:
                    # buy only if current asset is < 0
                    buy_num_shares = min(
                        action, abs(self.state[index + self.stock_dim + 2*3])
                    )
                    buy_amount = (
                        self.state[index + 2*3]
                        * buy_num_shares
                    )
                    # update balance
                    self.state[3] += buy_amount # limit
                    self.state[4] -= buy_amount * self.buy_cost_pct[index] # credit balance
                    self.state[5] -= buy_amount * self.buy_cost_pct[index] # equity
                    self.state[index + self.stock_dim + 2*3] += buy_num_shares # holding shares
                    self.cost += (
                        self.state[index + 2*3]
                        * buy_num_shares
                        * self.buy_cost_pct[index]
                    )
                    self.trades += 1
                else:
                    buy_num_shares = 0
            else:
                buy_num_shares = 0

            return buy_num_shares

        # perform buy action based on the sign of the action
        if self.turbulence_threshold is not None:
            if self.turbulence >= self.turbulence_threshold:
                if self.state[index + 2*3] > 0:
                    # buy only if the price is > 0 (no missing data in this particular date)
                    # if turbulence goes over threshold, just clear out all positions
                    if self.state[index + self.stock_dim + 2*3] < 0:
                        # buy back only if current asset is < 0
                        buy_num_shares = abs(self.state[index + self.stock_dim + 2*3])
                        buy_amount = (
                            self.state[index + 3*2]
                            * buy_num_shares
                        )
                        # update balance
                        self.state[3] += buy_amount
                        self.state[4] -= buy_amount * self.buy_cost_pct[index] # credit balance
                        self.state[5] -= buy_amount * self.buy_cost_pct[index] # equity
                        self.state[index + self.stock_dim + 2*3] = 0
                        self.cost += (
                            self.state[index + 2*3]
                            * buy_num_shares
                            * self.buy_cost_pct[index]
                        )
                        self.trades += 1
                    else:
                        buy_num_shares = 0
                else:
                    buy_num_shares = 0
            else:
                buy_num_shares = _do_buy_short_normal()
        else:
            buy_num_shares = _do_buy_short_normal()

        return buy_num_shares

    
    def _check_one_position_only(self, actions):
        for i in range(self.stock_dim):
            a = actions[i] + actions[i + self.stock_dim] # combine actions for long and short
            if self.state[i + self.stock_dim + 2*3]>0: # if previous in long, put action in long
                actions[i] = a
                actions[i+self.stock_dim] = 0
            elif self.state[i + self.stock_dim + 2*3]<0: # previous in short, then put action in short
                actions[i+self.stock_dim] = a
                actions[i] = 0
            else: # not holding it previously
                if a>0: # expect to be up, put it into long
                    actions[i] = a
                    actions[i+self.stock_dim] = 0
                elif a<0: # expect to be down, put it into short
                    actions[i+self.stock_dim] = a
                    actions[i] = 0
                else:
                    actions[i] = 0
                    actions[i+self.stock_dim] = 0
        return actions


    def _make_plot(self):
        plt.plot(self.asset_memory, "r")
        plt.savefig(f"results/account_value_trade_{self.episode}.png")
        plt.close()

    def step(self, actions):
        self.terminal = self.day >= len(self.df.index.unique()) - 1
        if self.terminal:
            # print(f"Episode: {self.episode}")
            if self.make_plots:
                self._make_plot()
            end_total_asset = self.state[2] + self.state[3+2]
            df_total_value = pd.DataFrame(self.asset_memory)
            tot_reward = end_total_asset - self.asset_memory[0]  # initial_amount is only cash part of our initial asset
            df_total_value.columns = ["account_value"]
            df_total_value["date"] = self.date_memory
            df_total_value["daily_return"] = df_total_value["account_value"].pct_change(
                1
            )
            if df_total_value["daily_return"].std() != 0:
                sharpe = (
                    (252**0.5)
                    * df_total_value["daily_return"].mean()
                    / df_total_value["daily_return"].std()
                )
            df_rewards = pd.DataFrame(self.rewards_memory)
            df_rewards.columns = ["account_rewards"]
            df_rewards["date"] = self.date_memory[:-1]
            if self.episode % self.print_verbosity == 0:
                print(f"day: {self.day}, episode: {self.episode}")
                print(f"begin_total_asset: {self.asset_memory[0]:0.2f}")
                print(f"end_total_asset: {end_total_asset:0.2f}")
                print(f"total_reward: {tot_reward:0.2f}")
                print(f"total_cost: {self.cost:0.2f}")
                print(f"total_trades: {self.trades}")
                if df_total_value["daily_return"].std() != 0:
                    print(f"Sharpe: {sharpe:0.3f}")
                print("=================================")

            if (self.model_name != "") and (self.mode != ""):
                df_actions = self.save_action_memory()
                df_actions.to_csv(
                    "results/actions_{}_{}_{}.csv".format(
                        self.mode, self.model_name, self.iteration
                    )
                )
                df_total_value.to_csv(
                    "results/account_value_{}_{}_{}.csv".format(
                        self.mode, self.model_name, self.iteration
                    ),
                    index=False,
                )
                df_rewards.to_csv(
                    "results/account_rewards_{}_{}_{}.csv".format(
                        self.mode, self.model_name, self.iteration
                    ),
                    index=False,
                )
                plt.plot(self.asset_memory, "r")
                plt.savefig(
                    "results/account_value_{}_{}_{}.png".format(
                        self.mode, self.model_name, self.iteration
                    )
                )
                plt.close()

            # Add outputs to logger interface
            # logger.record("environment/portfolio_value", end_total_asset)
            # logger.record("environment/total_reward", tot_reward)
            # logger.record("environment/total_reward_pct", (tot_reward / (end_total_asset - tot_reward)) * 100)
            # logger.record("environment/total_cost", self.cost)
            # logger.record("environment/total_trades", self.trades)

            return self.state, self.reward, self.terminal, False, {}

        else:
            # print('################ day: {} ################ '.format(self.day))
            actions = actions * self.hmax  # actions initially is scaled between -1 to 1
            actions = actions.astype(int)  # convert into integer because we can't by fraction of shares

            # a stock can only be long or short
            actions = self._check_one_position_only(actions)
            long_actions = actions[:self.stock_dim]
            short_actions = actions[self.stock_dim:]

            begin_total_asset = self.state[2] + self.state[2+3]
            
            
            ################ long position
            if self.turbulence_threshold is not None:
                if self.turbulence >= self.turbulence_threshold:
                    long_actions = np.array([-self.hmax] * self.stock_dim)

            argsort_long_actions = np.argsort(long_actions)
            sell_long_index = argsort_long_actions[: np.where(long_actions < 0)[0].shape[0]]
            buy_long_index = argsort_long_actions[::-1][: np.where(long_actions > 0)[0].shape[0]]

            for index in sell_long_index:
                long_actions[index] = self._sell_long_stock(index, long_actions[index]) * (-1)

            for index in buy_long_index:
                long_actions[index] = self._buy_long_stock(index, long_actions[index])

            
            ############## short position
            if self.turbulence_threshold is not None:
                if self.turbulence >= self.turbulence_threshold:
                    short_actions = np.array([-self.hmax] * self.stock_dim)

            argsort_short_actions = np.argsort(short_actions)
            sell_short_index = argsort_short_actions[: np.where(short_actions < 0)[0].shape[0]]
            buy_short_index = argsort_short_actions[::-1][: np.where(short_actions > 0)[0].shape[0]]           

            for index in buy_short_index:
                short_actions[index] = self._buy_short_stock(index, short_actions[index])


            for index in sell_short_index:              
                short_actions[index] = self._sell_short_stock(index, short_actions[index]) * (-1)

            self.actions_memory.append(np.concatenate([long_actions,short_actions]))


            cur_date_info = datetime.strptime(self.df.loc[self.day , "date"].iloc[0,], "%Y-%m-%d")

            
            match self.period:
                case "Day":
                    if self.day != 0 and self.day % self.num_periods == 0:
                        self.period_counter = self.num_periods
                case "Week":
                    if self.week != cur_date_info.isocalendar().week:
                        self.period_counter += 1                  
                case "Month":
                    if self.month != cur_date_info.month:
                        self.period_counter += 1
                case "Year":
                    if self.year != cur_date_info.year:
                        self.period_counter += 1

            self.weekday = cur_date_info.isocalendar().weekday
            self.week = cur_date_info.isocalendar().week
            self.month = cur_date_info.month
            self.year = cur_date_info.isocalendar().year

            if self.period_counter >= self.num_periods:
                self._update_loan()
                self._update_credit()
                self.period_counter = 0
            else:
                if self._check_long_maintenance() < 0.3:
                    self._update_loan()
                if self._check_short_maintenance() < 0.3:
                    self._update_credit()          

            ############## state: s -> s+1
            self.day += 1
            self.data = self.df.loc[self.day, :]
            if self.turbulence_threshold is not None:
                if len(self.df.tic.unique()) == 1:
                    self.turbulence = self.data[self.risk_indicator_col]
                elif len(self.df.tic.unique()) > 1:
                    self.turbulence = self.data[self.risk_indicator_col].values[0]
            self.state = self._update_state()

            end_total_asset = self.state[2] + self.state[2+3] 
            self.asset_memory.append(end_total_asset)
            self.date_memory.append(self._get_date())
            self.reward = end_total_asset - begin_total_asset
            
            if len(self.asset_memory)>=5:
                daily_return = pd.Series(self.asset_memory[-5:]).pct_change(1)
                sharpe = (
                        (252**0.5)
                        * daily_return.mean()
                        / daily_return.std()
                    )
            else:
                sharpe = 0

            self.rewards_memory.append(self.reward)
            self.reward = self.reward * self.reward_scaling + sharpe * self.penalty_sharpe

            self.state_memory.append(
                self.state
            )  # add current state in state_recorder for each step

        return self.state, self.reward, self.terminal, False, {}

    def reset(
        self,
        *,
        seed=None,
        options=None,
    ):
        # initiate state
        self.day = 0
        self.data = self.df.loc[self.day, :]
        self.state = self._initiate_margin_state()

        if self.initial:
            self.asset_memory = [self.initial_amount]
        else:
            previous_total_asset = self.previous_state[2] + self.previous_state[2+3]
            self.asset_memory = [previous_total_asset]

        self.turbulence = 0
        self.cost = 0
        self.trades = 0
        self.terminal = False
        # self.iteration=self.iteration
        self.rewards_memory = []
        self.actions_memory = []
        self.state_memory = []
        self.date_memory = [self._get_date()]

        self.episode += 1

        return self.state, {}
    
    def _check_long_maintenance(self):
        market = np.array(self.state[2*3: (self.stock_dim + 2*3)]) * np.array(
                self.state[(self.stock_dim + 2*3): (self.stock_dim * 2 + 2*3)])
        long_market = sum(market[market > 0])
        equity = self.state[2]

        maintenance = equity/long_market if long_market != 0 else 1
        return maintenance

    def _check_short_maintenance(self):
        market = np.array(self.state[2*3: (self.stock_dim + 2*3)]) * np.array(
                self.state[(self.stock_dim + 2*3): (self.stock_dim * 2 + 2*3)])
        short_market = abs(sum(market[market < 0]))
        equity = self.state[5]

        maintenance = equity/short_market if short_market != 0 else 1
        
        return maintenance

    def render(self, mode="human", close=False):
        return self.state


    def _initiate_margin_state(self):
        if self.initial:
            # For Initial State
            equity_long = self.long_short_ratio/(self.long_short_ratio+1) * self.initial_amount # 50k
            available_cash_long = equity_long * self.margin # 100k
            loan = equity_long * (self.margin - 1) # 50k

            equity_short = self.initial_amount - equity_long # 50k
            available_amount_short = equity_short * self.margin # 100k
            credit = available_amount_short + equity_short

            state = (
                [available_cash_long, loan, equity_long] # cash for long, loan, equity
                + [available_amount_short, credit, equity_short] # amount for short, deposit, equity
                + self.data.close.values.tolist()
                + self.num_stock_shares
                + sum(
                    (
                        self.data[tech].values.tolist()
                        for tech in self.tech_indicator_list
                    ),
                    [],
                )
            ) 
        else:
            # Using Previous State
            state = (
                self.previous_state[0:6]
                + self.data.close.values.tolist()
                + self.previous_state[
                    (self.stock_dim + 2*3) : (self.stock_dim * 2 + 2*3) # previous shares
                ]
                + sum(
                    (
                        self.data[tech].values.tolist()
                        for tech in self.tech_indicator_list 
                    ),
                    [],
                )
            )
            
        return state

    def _update_loan(self):
        long_cash, loan = self.state[0], self.state[1]
        market = np.array(self.state[2*3: (self.stock_dim + 2*3)]) * np.array(
            self.state[(self.stock_dim + 2*3): (self.stock_dim * 2 + 2*3)])
        long_equity = self.state[2]
        loan_diff = long_equity - loan
        
        if loan_diff > 0:  # earn profit, can borrow more cash
            loan = long_equity
            long_cash += loan_diff
            self.state[0:2] = [long_cash, loan]
        else:  # loss, need to return some cash to loan. if still not meet requirement, sell long
            # return_cash = min(long_cash, abs(loan_diff))         
            if long_cash > abs(loan_diff):
                long_cash -= abs(loan_diff)
                loan -= abs(loan_diff)
                self.state[0:2] = [long_cash, loan]
            else:
                loan_rest = abs(loan_diff) - long_cash  # still owe this value
                long_cash = 0  # first return all long_cash
                self.state[0] = 0
                
                
                argsort_market = np.argsort(market)  # sort based on market value, index with small value first
                argsort_long = argsort_market[-np.where(market>0)[0].shape[0]:] # start with the smallest long market
                
                if self.partialtrade == True:
                    for i in argsort_long: 
                        predicted_sell_amount = self.state[2*3 + i] * self.state[self.stock_dim + 2*3 + i] * (1 - self.sell_cost_pct[i])
                        
                        if predicted_sell_amount < loan_rest: 
                            self._sell_long_stock(i, self.state[self.stock_dim + 2*3 + i]) 
                            loan_rest -= predicted_sell_amount
                            self.state[0] = 0 
                        else:
                            predicted_share_count = math.ceil(loan_rest / (self.state[2*3 + i] * (1 - self.sell_cost_pct[i])))
                            self._sell_long_stock(
                                i, predicted_share_count)
                            self.state[0] -= loan_rest 
                            break  
                    self.state[1] -= abs(loan_diff)
                
                else:
                    for i in argsort_long:    
                        self._sell_long_stock(i, self.state[self.stock_dim + 2*3 + i])  # sell the one with the lowest market value, change the market and cash in state in this process
                        
                        if market[i] < loan_rest: 
                            loan_rest -= market[i]
                            self.state[0] = 0 # return cash to loan
                        else:
                            self.state[0] -= loan_rest # return cash to loan, and keep rest of cash
                            break  # if satisfied stop
                    self.state[1] -= abs(loan_diff)
          
    def _update_credit(self):
        limit, credit, short_equity = self.state[3], self.state[4], self.state[5]
        market = np.array(self.state[2*3: (self.stock_dim + 2*3)]) * np.array(
            self.state[(self.stock_dim + 2*3): (self.stock_dim * 2 + 2*3)])
        short_market = abs(sum(market[market < 0]))
        borrow_limit = limit + short_market
        borrow_diff = self.margin * short_equity - borrow_limit

        if borrow_diff > 0: # earn benefit, can short more         
            self.state[3] += borrow_diff # increase available limit
            self.state[4] += borrow_diff           
        else: # loss, need to decrease the borrow limit
            if limit > abs(borrow_diff):                 
                self.state[3] += borrow_diff
                self.state[4] += borrow_diff              
            else: 
                borrow_rest = borrow_diff + limit
                self.state[3] = 0 # first clear available limit              
                argsort_market = np.argsort(market)  # sort based on market value, index with small value first
                argsort_short = argsort_market[:np.where(market<0)[0].shape[0]][::-1] # start with the smallest long market
                
                if self.partialtrade == True:
                    for i in argsort_short:                   
                        predicted_buy_amount = self.state[2*3 + i] * self.state[self.stock_dim + 2*3 + i]
                        if predicted_buy_amount > borrow_rest: 
                            self._buy_short_stock(i, abs(self.state[2*3 + self.stock_dim + i]))
                            borrow_rest += abs(predicted_buy_amount)
                            self.state[3] = 0                
                        else:
                            predicted_share_count = math.ceil(abs(borrow_rest) / (self.state[2*3 + i] ))
                            self._buy_short_stock(
                                i, predicted_share_count)                       
                            self.state[3] -= abs(borrow_rest)
                            break
                    self.state[4] -= abs(borrow_diff)
                
                else:
                    for i in argsort_short:
                        self._buy_short_stock(i, abs(self.state[2*3 + self.stock_dim + i])) # holding shares<0, need to buy positive number
                        if market[i] > borrow_rest: # both negative
                            borrow_rest += abs(market[i])
                            self.state[3] = 0                
                        else:
                            self.state[3] -= abs(borrow_rest)
                            break
                    self.state[4] -= abs(borrow_diff)



    def _update_state(self):
        # update long
        long_cash, loan = self.state[0], self.state[1]
        market = np.array(self.data.close.values.tolist()) * np.array(
            self.state[(self.stock_dim + 2*3): (self.stock_dim * 2 + 2*3)])
        long_market = sum(market[market > 0])
        long_equity = long_cash + long_market - loan

        # update short
        limit, credit, previous_equity = self.state[3], self.state[4], self.state[5]
        short_market = abs(sum(market[market < 0])) 
        short_equity = credit - limit - short_market
        
        # check short equity
        previous_market = np.array(self.state[2*3: (self.stock_dim + 2*3)]) * np.array(
            self.state[(self.stock_dim + 2*3): (self.stock_dim * 2 + 2*3)])
        previous_short = abs(sum(previous_market[previous_market < 0]))
        diff = previous_short - short_market
        short_actual_equity = self.state[5] + diff
        

        if short_actual_equity < 0:
            print('No short equity anymore!')
            exit()
    
        state = (
            [long_cash, loan, long_equity] 
            + [limit, credit, short_equity]
            + self.data.close.values.tolist()
            + list(self.state[(self.stock_dim + 2*3) : (self.stock_dim * 2 + 2*3)])
            + sum(
                (
                    self.data[tech].values.tolist()
                    for tech in self.tech_indicator_list
                ),
                [],
            )
        )


        return state

    def _get_date(self):
        if len(self.df.tic.unique()) > 1:
            date = self.data.date.unique()[0]
        else:
            date = self.data.date
        return date

    # add save_state_memory to preserve state in the trading process
    def save_state_memory(self):
        if len(self.df.tic.unique()) > 1:
            # date and close price length must match actions length
            date_list = self.date_memory[:-1]
            df_date = pd.DataFrame(date_list)
            df_date.columns = ["date"]

            state_list = [x[:2*3+2*self.stock_dim] for x in self.state_memory]
            df_states = pd.DataFrame(
                state_list,
                columns=['cash','loan','long_equity']
                        + ['limit','credit','short_equity']
                        + [x+"_c" for x in self.data.tic.values]+[x+"_h" for x in self.data.tic.values],
            )
            df_states.index = df_date.date
            # df_actions = pd.DataFrame({'date':date_list,'actions':action_list})
        else:
            date_list = self.date_memory[:-1]
            state_list = self.state_memory
            df_states = pd.DataFrame({"date": date_list, "states": state_list})
        return df_states

    def save_asset_memory(self):
        date_list = self.date_memory
        asset_list = self.asset_memory
        df_account_value = pd.DataFrame(
            {"date": date_list, "account_value": asset_list}
        )
        return df_account_value

    def save_action_memory(self):
        
        # date and close price length must match actions length
        date_list = self.date_memory[:-1]
        df_date = pd.DataFrame(date_list)
        df_date.columns = ["date"]

        action_list = self.actions_memory
        df_actions = pd.DataFrame(action_list)
        df_actions.columns = [x+"_l" for x in self.data.tic.values] + [x+"_s" for x in self.data.tic.values]
        df_actions.index = df_date.date
        # df_actions = pd.DataFrame({'date':date_list,'actions':action_list})
    
        return df_actions

    def _seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)
        return [seed]

    def get_sb_env(self):
        e = DummyVecEnv([lambda: self])
        obs = e.reset()
        return e, obs

#--------------------------------------------------------------------------------------------

# from __future__ import annotations

# import gymnasium as gym
# import numpy as np
# import pandas as pd
# from gymnasium import spaces
# from gymnasium.utils import seeding
# from stable_baselines3.common.vec_env import DummyVecEnv
# from datetime import datetime
# import math


# class MarginTradingEnv(gym.Env):
#     """Long-only margin trading environment (stable, simplified).

#     Key changes from original:
#     - SHORT selling removed entirely (no short logic, no short equity)
#     - No borrowing/complex margin updates (keeps simple cash + holdings)
#     - Observation shape is computed by the env and always consistent
#     - Actions are one continuous value per asset in [-1,1], scaled by hmax
#     - Positive action -> buy (up to available cash), negative -> sell
#     - Safe numeric operations (nan/inf protection)
#     - Save/return observations as numpy.float32 arrays (SB3-compatible)
#     """

#     metadata = {"render.modes": ["human"]}

#     def __init__(
#         self,
#         df: pd.DataFrame,
#         stock_dim: int,
#         hmax: int = 1,
#         initial_amount: float = 100000,
#         num_stock_shares: list[int] | None = None,
#         buy_cost_pct: list[float] | None = None,
#         sell_cost_pct: list[float] | None = None,
#         reward_scaling: float = 1e-4,
#         state_space: int | None = None,  # optional - env will compute own state size
#         action_space: int | None = None,  # optional - prefer stock_dim
#         tech_indicator_list: list[str] | None = None,
#         make_plots: bool = False,
#         print_verbosity: int = 50,
#     ):
#         super().__init__()
#         self.df = df.copy()
#         self.stock_dim = int(stock_dim)
#         self.hmax = int(hmax)
#         self.initial_amount = float(initial_amount)
#         self.num_stock_shares = (
#             num_stock_shares if num_stock_shares is not None else [0] * self.stock_dim
#         )
#         self.buy_cost_pct = (
#             buy_cost_pct if buy_cost_pct is not None else [0.0] * self.stock_dim
#         )
#         self.sell_cost_pct = (
#             sell_cost_pct if sell_cost_pct is not None else [0.0] * self.stock_dim
#         )
#         self.reward_scaling = float(reward_scaling)
#         self.tech_indicator_list = tech_indicator_list or []
#         self.make_plots = make_plots
#         self.print_verbosity = print_verbosity

#         # internal counters
#         self.day = 0
#         self.episode = 0

#         # Validate df has expected layout (grouped by date with tic column)
#         # many FinRL datasets use multirows per date; we rely on .loc[day, :]

#         # Build initial state vector (we'll keep it consistent):
#         # state layout (long-only simplified):
#         # [cash, equity] + close_prices (stock_dim) + holdings (stock_dim) + technicals (stock_dim * len(tech_indicators))
#         self._build_state_layout()

#         # Create observation and action spaces
#         self.observation_space = spaces.Box(
#             low=-np.inf, high=np.inf, shape=(self.state_size,), dtype=np.float32
#         )
#         act_dim = action_space if action_space is not None else self.stock_dim
#         self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(int(act_dim),), dtype=np.float32)

#         # memory
#         self.asset_memory = []
#         self.actions_memory = []
#         self.state_memory = []
#         self.date_memory = []

#         # RNG
#         self._seed()

#         # initialize
#         self.reset()

#     def _build_state_layout(self):
#         # compute dims
#         n_tech = len(self.tech_indicator_list)
#         # state_size as described above
#         self.state_size = 2 + self.stock_dim + self.stock_dim + self.stock_dim * n_tech
#         # friendly name
#         self._n_tech = n_tech

#     # ---------------------- low level trading ops ----------------------
#     def _sell_asset(self, index: int, qty: int) -> int:
#         """Sell up to qty units of asset 'index'. Returns actual sold units."""
#         if qty <= 0:
#             return 0
#         held = int(self.holdings[index])
#         sell_units = min(held, qty)
#         if sell_units <= 0:
#             return 0
#         price = float(self.prices[index])
#         proceeds = price * sell_units * (1 - self.sell_cost_pct[index])
#         self.cash += proceeds
#         self.cost += price * sell_units * self.sell_cost_pct[index]
#         self.trades += 1
#         self.holdings[index] -= sell_units
#         return sell_units

#     def _buy_asset(self, index: int, qty: int) -> int:
#         """Buy up to qty units of asset 'index' given available cash. Returns actual bought units."""
#         if qty <= 0:
#             return 0
#         price = float(self.prices[index])
#         # total price including fees
#         total_cost = price * qty * (1 + self.buy_cost_pct[index])
#         if total_cost <= 0:
#             return 0
#         # available cash
#         max_affordable = int(self.cash // (price * (1 + self.buy_cost_pct[index]) + 1e-9))
#         buy_units = min(max_affordable, qty)
#         if buy_units <= 0:
#             return 0
#         spent = price * buy_units * (1 + self.buy_cost_pct[index])
#         fee = price * buy_units * self.buy_cost_pct[index]
#         self.cash -= spent
#         self.cost += fee
#         self.trades += 1
#         self.holdings[index] += buy_units
#         return buy_units

#     # ---------------------- environment API ----------------------
#     def reset(self, *, seed=None, options=None):
#         # standard reset
#         if seed is not None:
#             self._seed(seed)

#         self.day = 0
#         # initialize price row for current day
#         self._set_row(self.day)

#         # initial accounting
#         self.cash = float(self.initial_amount)
#         self.holdings = np.array(self.num_stock_shares, dtype=np.int32)
#         self.cost = 0.0
#         self.trades = 0
#         self.rewards = []

#         self.asset_memory = [self._current_total_asset()]
#         self.actions_memory = []
#         self.state_memory = []
#         self.date_memory = [self._get_date()]

#         self.episode += 1

#         obs = self._get_observation()
#         return obs, {}

#     def step(self, actions):
#         """Actions: array-like of length stock_dim in [-1,1]

#         Behavior:
#          - actions scaled by hmax and rounded to int
#          - positive -> buy, negative -> sell
#         """
#         assert len(actions) == self.action_space.shape[0], (
#             f"Action length {len(actions)} doesn't match env action dim {self.action_space.shape[0]}"
#         )

#         # scale
#         scaled = np.clip(actions, -1, 1) * self.hmax
#         scaled = np.round(scaled).astype(int)

#         # reset counters for this step
#         self.trades = 0
#         step_cost = 0.0

#         # apply actions per-asset
#         for i, a in enumerate(scaled[: self.stock_dim]):
#             if a > 0:
#                 # buy
#                 bought = self._buy_asset(i, int(a))
#             elif a < 0:
#                 sold = self._sell_asset(i, int(abs(a)))
#             # else zero

#         self.actions_memory.append(scaled.copy())

#         # advance day
#         self.day += 1
#         done = self.day >= len(self.df.index.unique())

#         if not done:
#             self._set_row(self.day)

#         # compute new account value and reward
#         cur_total = self._current_total_asset()
#         prev_total = self.asset_memory[-1]
#         reward = (cur_total - prev_total) * self.reward_scaling

#         # keep track
#         self.asset_memory.append(cur_total)
#         self.state_memory.append(self._get_observation())
#         self.date_memory.append(self._get_date())

#         info = {
#             "total_asset": cur_total,
#             "cash": float(self.cash),
#             "holdings": self.holdings.copy(),
#             "cost": float(self.cost),
#             "trades": int(self.trades),
#         }

#         if done:
#             # final observation should still be returned in SB3 style
#             obs = self._get_observation()
#             return obs, reward, True, False, info
#         else:
#             obs = self._get_observation()
#             return obs, reward, False, False, info

#     # ---------------------- helpers ----------------------
#     def _set_row(self, day: int):
#         """Set price vector and tech features for given day index."""
#         # we assume df is arranged so that each day has stock_dim rows (tic per row)
#         # find the day group
#         try:
#             day_data = self.df.loc[day]
#         except Exception:
#             # fallback: if df indexed by integer position, use iloc
#             day_data = self.df.iloc[day * self.stock_dim : (day + 1) * self.stock_dim]

#         # If day_data is a Series (single asset), convert to DataFrame
#         if isinstance(day_data, pd.Series):
#             day_data = pd.DataFrame([day_data])

#         # Ensure ordering by tic consistent
#         # Extract closing prices in order of unique tics
#         # many FinRL datasets provide column 'close' in day_data
#         closes = day_data["close"].values
#         # protect shape
#         if len(closes) != self.stock_dim:
#             # try reshaping by taking first stock_dim values
#             closes = np.resize(closes, self.stock_dim)

#         self.prices = np.array(closes, dtype=np.float32)

#         # technical features per asset concatenated (not used individually here, but retained)
#         tech_list = []
#         for tech in self.tech_indicator_list:
#             if tech in day_data.columns:
#                 col = day_data[tech].values
#                 if len(col) != self.stock_dim:
#                     col = np.resize(col, self.stock_dim)
#                 tech_list.append(col)
#             else:
#                 tech_list.append(np.zeros(self.stock_dim, dtype=np.float32))

#         if tech_list:
#             self.tech_values = np.stack(tech_list, axis=1)  # shape (stock_dim, n_tech)
#         else:
#             self.tech_values = np.zeros((self.stock_dim, 0), dtype=np.float32)

#     def _current_total_asset(self) -> float:
#         # total = cash + sum(price * holdings)
#         market_val = float(np.dot(self.prices, self.holdings))
#         return float(self.cash + market_val)

#     def _get_observation(self):
#         # build obs according to layout: [cash, equity] + prices + holdings + technicals (flattened)
#         cash = float(self.cash)
#         equity = float(np.dot(self.prices, self.holdings))
#         prices = self.prices.tolist()
#         holdings = self.holdings.tolist()
#         # flatten technicals as asset-major
#         tech_flat = []
#         if self._n_tech > 0:
#             # tech_values shape (stock_dim, n_tech)
#             tech_flat = self.tech_values.flatten().tolist()

#         state_list = [cash, equity] + prices + holdings + tech_flat
#         # numeric safety
#         state_arr = np.array(state_list, dtype=np.float32)
#         state_arr = np.nan_to_num(state_arr, nan=0.0, posinf=1e9, neginf=-1e9)
#         return state_arr

#     def _get_date(self):
#         # attempt to extract readable date for current day
#         try:
#             day_data = self.df.loc[self.day]
#         except Exception:
#             day_data = self.df.iloc[self.day * self.stock_dim : (self.day + 1) * self.stock_dim]

#         if isinstance(day_data, pd.Series):
#             return str(day_data.get("date", ""))
#         else:
#             # first row date
#             val = day_data.iloc[0].get("date", "") if not day_data.empty else ""
#             return str(val)

#     def save_asset_memory(self):
#         df_account = pd.DataFrame({"date": self.date_memory, "account_value": self.asset_memory})
#         return df_account

#     def save_action_memory(self):
#         # convert actions history to DataFrame
#         if len(self.actions_memory) == 0:
#             return pd.DataFrame()
#         actions = np.vstack(self.actions_memory)
#         cols = [f"asset_{i}" for i in range(actions.shape[1])]
#         df_actions = pd.DataFrame(actions, columns=cols)
#         df_actions.index = self.date_memory[:-1]
#         return df_actions

#     def save_state_memory(self):
#         if len(self.state_memory) == 0:
#             return pd.DataFrame()
#         states = np.vstack(self.state_memory)
#         cols = [f"s_{i}" for i in range(states.shape[1])]
#         df_states = pd.DataFrame(states, columns=cols)
#         df_states.index = self.date_memory[1:]
#         return df_states

#     def render(self, mode="human"):
#         print(f"Day {self.day} | Cash {self.cash:.2f} | Total {self._current_total_asset():.2f}")

#     def _seed(self, seed=None):
#         self.np_random, seed = seeding.np_random(seed)
#         return [seed]

#     def get_sb_env(self):
#         e = DummyVecEnv([lambda: self])
#         obs = e.reset()
#         return e, obs
