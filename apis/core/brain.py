import numpy as np
import pandas as pd

class MetaController:
    """
    The conscious decision maker.
    Chooses actions based on a learned Q-table to maximize long-term rewards.
    """

    def __init__(self, actions, learning_rate=0.1, reward_decay=0.95, e_greedy=0.95, e_greedy_decay=0.99):
        self.actions = actions  # a list
        self.lr = learning_rate
        self.gamma = reward_decay
        self.epsilon = e_greedy
        self.epsilon_decay = e_greedy_decay
        self.q_table = pd.DataFrame(columns=self.actions, dtype=np.float64)

    def choose_action(self, observation):
        """
        Choose action from Q-table.
        """
        self.check_state_exist(observation)
        # action selection
        if np.random.uniform() < self.epsilon:
            # choose best action
            state_action = self.q_table.loc[observation, :]
            # some actions may have the same value, randomly choose on in this case
            action = np.random.choice(state_action[state_action == np.max(state_action)].index)
        else:
            # choose random action
            action = np.random.choice(self.actions)

        # Decay epsilon
        self.epsilon *= self.epsilon_decay

        return action

    def learn(self, s, a, r, s_):
        """
        Update Q-table.
        """
        self.check_state_exist(s_)
        q_predict = self.q_table.loc[s, a]
        if s_ != 'terminal':
            q_target = r + self.gamma * self.q_table.loc[s_, :].max()  # next state is not terminal
        else:
            q_target = r  # next state is terminal
        self.q_table.loc[s, a] += self.lr * (q_target - q_predict)  # update

    def check_state_exist(self, state):
        """
        Add state to Q-table if it doesn't exist.
        """
        if state not in self.q_table.index:
            # Create a new DataFrame for the new state and concatenate it
            new_row = pd.DataFrame(
                [[0]*len(self.actions)],
                index=[state],
                columns=self.q_table.columns
            )
            self.q_table = pd.concat([self.q_table, new_row])
