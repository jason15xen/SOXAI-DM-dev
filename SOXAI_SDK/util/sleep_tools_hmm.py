# -*- coding: utf-8 -*-
"""
@author: SabrinaCrepaldi
"""
import os
# =========================
# Modules
# =========================
import pickle
import numpy as np
import pandas as pd


# =========================
# Classes and Functions
# =========================
class ProbabilityVector:

    def __init__(self, probabilities: dict):
        states = probabilities.keys()
        probs = probabilities.values()
        assert len(states) == len(probs), "The probabilities must match the states."
        assert len(states) == len(set(states)), "The states must be unique."
        assert abs(sum(probs) - 1.0) < 1e-12, "The probabilities must sum up to 1."
        assert len(list(filter(lambda x: 0 <= x <= 1, probs))) == len(
            probs), "The probabilities must be numbers in the interval of [0, 1]."

        self.states = sorted(probabilities)
        self.values = np.array(list(map(lambda x:
                                        probabilities[x], self.states))).reshape(1, -1)

    @classmethod
    def initialize(cls, states: list):
        size = len(states)
        rand = np.random.rand(size) / (size ** 2) + 1 / size
        rand /= rand.sum(axis=0)
        return cls(dict(zip(states, rand)))

    @classmethod
    def from_numpy(cls, array: np.ndarray, states: list):
        return cls(dict(zip(states, list(array))))

    @property
    def dict(self):
        return {k: v for k, v in zip(self.states, list(self.values.flatten()))}

    @property
    def df(self):
        return pd.DataFrame(self.values, columns=self.states, index=['probability'])

    def __repr__(self):
        return "P({}) = {}.".format(self.states, self.values)

    def __eq__(self, other):
        if not isinstance(other, ProbabilityVector):
            raise NotImplementedError
        if (self.states == other.states) and (self.values == other.values).all():
            return True
        return False

    def __getitem__(self, state: str) -> float:
        if state not in self.states:
            raise ValueError("Requesting unknown probability state from vector.")
        index = self.states.index(state)
        return float(self.values[0, index])

    def __mul__(self, other) -> np.ndarray:
        if isinstance(other, ProbabilityVector):
            return self.values * other.values
        elif isinstance(other, (int, float)):
            return self.values * other
        else:
            NotImplementedError

    def __rmul__(self, other) -> np.ndarray:
        return self.__mul__(other)

    def __matmul__(self, other) -> np.ndarray:
        if isinstance(other, ProbabilityMatrix):
            return self.values @ other.values

    def __truediv__(self, number) -> np.ndarray:
        if not isinstance(number, (int, float)):
            raise NotImplementedError
        x = self.values
        return x / number if number != 0 else x / (number + 1e-12)

    def argmax(self):
        index = self.values.argmax()
        return self.states[index]


class ProbabilityMatrix:
    def __init__(self, prob_vec_dict: dict):
        assert len(prob_vec_dict) > 1, "The number of input probability vector must be greater than 1."
        assert len(set([str(x.states) for x in
                        prob_vec_dict.values()])) == 1, "All internal states of all the vectors must be identical."
        assert len(prob_vec_dict.keys()) == len(set(prob_vec_dict.keys())), "All observables must be unique."

        self.states = sorted(prob_vec_dict)
        self.observables = prob_vec_dict[self.states[0]].states
        self.values = np.stack([prob_vec_dict[x].values \
                                for x in self.states]).squeeze()

    @classmethod
    def initialize(cls, states: list, observables: list):
        size = len(states)
        rand = np.random.rand(size, len(observables)) \
               / (size ** 2) + 1 / size
        rand /= rand.sum(axis=1).reshape(-1, 1)
        aggr = [dict(zip(observables, rand[i, :])) for i in range(0, len(states))]
        pvec = [ProbabilityVector(x) for x in aggr]
        return cls(dict(zip(states, pvec)))

    @classmethod
    def from_numpy(cls, array:
    np.ndarray,
                   states: list,
                   observables: list):
        p_vecs = [ProbabilityVector(dict(zip(observables, x))) \
                  for x in array]
        return cls(dict(zip(states, p_vecs)))

    @property
    def dict(self):
        return self.df.to_dict()

    @property
    def df(self):
        return pd.DataFrame(self.values,
                            columns=self.observables, index=self.states)

    def __repr__(self):
        return "PM {} states: {} -> obs: {}.".format(
            self.values.shape, self.states, self.observables)

    def __getitem__(self, observable: str) -> np.ndarray:
        if observable not in self.observables:
            raise ValueError("Requesting unknown probability observable from the matrix.")
        index = self.observables.index(observable)
        return self.values[:, index].reshape(-1, 1)


class HiddenMarkovChain:
    def __init__(self, T, E, pi):
        self.T = T  # transmission matrix A
        self.E = E  # emission matrix B
        self.pi = pi
        self.states = pi.states
        self.observables = E.observables

    def __repr__(self):
        return "HML states: {} -> observables: {}.".format(len(self.states), len(self.observables))

    @classmethod
    def initialize(cls, states: list, observables: list):
        T = ProbabilityMatrix.initialize(states, states)
        E = ProbabilityMatrix.initialize(states, observables)
        pi = ProbabilityVector.initialize(states)
        return cls(T, E, pi)

    def score(self, observations: list) -> float:
        alphas = self._alphas(observations)
        return float(alphas[-1].sum())


class HiddenMarkovChain_Simulation(HiddenMarkovChain):
    def run(self, length: int) -> (list, list):
        assert length >= 0, "The chain needs to be a non-negative number."
        s_history = [0] * (length + 1)
        o_history = [0] * (length + 1)

        prb = self.pi.values
        obs = prb @ self.E.values
        s_history[0] = str(np.random.choice(self.states, p=prb.flatten()))
        o_history[0] = str(np.random.choice(self.observables, p=obs.flatten()))
        t = 1
        while (t < length + 1):
            prb = self.T.values[self.states.index(s_history[t - 1]),
                  :]  # probability of future state given current state
            obs = (prb @ self.E.values).reshape(1, 5)
            s_history[t] = str(np.random.choice(self.states, p=prb.flatten()))
            o_history[t] = str(np.random.choice(self.observables, p=obs.flatten()))

            while (o_history[t] == self.observables[4] and t != length):
                o_history[t] = str(np.random.choice(self.observables, p=obs.flatten()))

            while ((s_history[t] == self.states[9] and t != length)):
                s_history[t] = str(np.random.choice(self.states, p=prb.flatten()))
                # rerun if end is predicted before the last position, or if bleeding is predicted after bleeding period
            t += 1
        return o_history, s_history


class HiddenMarkovChain_Uncover(HiddenMarkovChain_Simulation):

    def _alphas(self, observations: list) -> np.ndarray:
        alphas = np.zeros((len(observations), len(self.states)))
        alphas[0, :] = self.pi.values * self.E[observations[0]].T
        for t in range(1, len(observations)):
            alphas[t, :] = (alphas[t - 1, :] @ self.T.values) * 10 * self.E[observations[t]].T
        return alphas

    def _betas(self, observations: list) -> np.ndarray:
        betas = np.zeros((len(observations), len(self.states)))
        betas[-1, :] = 1

        for t in range(len(observations) - 2, -1, -1):
            betas[t, :] = (self.T.values @ (self.E[observations[t + 1]] * betas[t + 1, :].reshape(-1, 1)) * 10).reshape(
                1, -1)
        return betas

    def uncover(self, observations: list) -> list:
        '''Uncover the most probable sequence of states.'''

        # This is the only part that is modified to fit our needs.
        alphas = self._alphas(observations)
        betas = self._betas(observations)
        alpha_bet = alphas * betas

        maxargs = alpha_bet.argmax(axis=1)  # Most likely state for each measurement
        states = {0: '1NonREM', 1: '2NonREM', 2: '3NonREM', 3: '4REM'}
        seq = [states[i] for i in maxargs]

        return seq


def HMM_load_model(kmeans_path='sleep_tools_hmm_kmeans_model.pkl'):
    '''A function to load the Hidden Markov Model and K-Means Clustering Model.

        Args:
           kmeans_path: the path where the K-Means Model is stored (path to the .pkl file)

        Returns:
            kmeans: The loaded KMeans Clustering Model
            hmc: The generated Hidden Markov Model
            chosen_features: The features used in the K-Means Clustering Model
            clusters: The clusters (observations) used in the K-Means Clustering Model
    '''

    # (1) Pi state
    pi = ProbabilityVector({'1NonREM': 0.392, '2NonREM': 0.314, '3NonREM': 0, '4REM': 0.294})
    # pi = ProbabilityVector({'1NonREM': 0.45, '2NonREM': 0.45, '3NonREM': 0, '4REM': 0.1})

    # (2) Transmission matrix
    transmission_probabilities = {}
    transmission_probabilities["p1"] = ProbabilityVector(
        {'1NonREM': 0.03448276, '2NonREM': 0.68965517, '3NonREM': 0.03448276, '4REM': 0.24137931})
    transmission_probabilities["p2"] = ProbabilityVector(
        {'1NonREM': 0.05369128, '2NonREM': 0.77516779, '3NonREM': 0.09060403, '4REM': 0.0805369})
    transmission_probabilities["p3"] = ProbabilityVector(
        {'1NonREM': 0.05681818, '2NonREM': 0.21590909, '3NonREM': 0.68181818, '4REM': 0.04545455})
    transmission_probabilities["p4"] = ProbabilityVector(
        {'1NonREM': 0.03428571, '2NonREM': 0.14857143, '3NonREM': 0.0, '4REM': 0.81714286})
    trans_matrx = ProbabilityMatrix(
        {'1NonREM': transmission_probabilities["p1"], '2NonREM': transmission_probabilities["p2"],
         '3NonREM': transmission_probabilities["p3"], '4REM': transmission_probabilities["p4"]})

    # (3) Emission matrix
    # The clusters represent the observation groups
    clusters = ['1', '2', '3', '4', '5', '6', '7', '8', '9', '9.2']
    emission_probabilities = {}
    v1 = {'1': 0.1, '2': 0.16666666666666666, '3': 0.1,
          '4': 0.13333333333333333, '5': 0.06666666666666667, '6': 0,
          '7': 0, '8': 0.2, '9': 0.1, '9.2': 0.13333333333333333}

    v2 = {'1': 0.08737864077669903, '2': 0.18122977346278318, '3': 0.09385113268608414,
          '4': 0.12297734627831715, '5': 0.11650485436893204, '6': 0.05501618122977346,
          '7': 0.05825242718446602, '8': 0.08090614886731391, '9': 0.13592233009708737, '9.2': 0.06796116504854369}

    v3 = {'1': 0.09090909090909091, '2': 0.125, '3': 0.06818181818181818,
          '4': 0.07954545454545454, '5': 0.22727272727272727, '6': 0.022727272727272728,
          '7': 0.045454545454545456, '8': 0.056818181818181816, '9': 0.25, '9.2': 0.03409090909090909}

    v4 = {'1': 0.08888888888888889, '2': 0.18333333333333332, '3': 0.08333333333333333,
          '4': 0.15, '5': 0.1111111111111111, '6': 0.044444444444444446,
          '7': 0.044444444444444446, '8': 0.17777777777777778, '9': 0.03333333333333333, '9.2': 0.08333333333333333}

    emission_probabilities['v1'] = ProbabilityVector(v1)
    emission_probabilities['v2'] = ProbabilityVector(v2)
    emission_probabilities['v3'] = ProbabilityVector(v3)
    emission_probabilities['v4'] = ProbabilityVector(v4)
    emission_mtrx = ProbabilityMatrix({'1NonREM': emission_probabilities["v1"],
                                       '2NonREM': emission_probabilities["v2"],
                                       '3NonREM': emission_probabilities["v3"],
                                       '4REM': emission_probabilities["v4"]})

    # (4) K-Means Model
    # The clusters represent the observation groups
    # The KMeans Model matches the chosen features (so another model should be generate if we change the features used)
    chosen_features = ['HR_diff', 'HRV_diff', 'HR_kinnunen']
    directory = os.path.dirname(__file__)
    with open(os.path.join(directory, kmeans_path), 'rb') as f:
        kmeans = pickle.load(f)  # cluster_num = 10

    # (5) Hidden Markov Model (HMM)
    hmc = HiddenMarkovChain_Uncover(trans_matrx, emission_mtrx, pi)
    return kmeans, hmc, chosen_features, clusters

def hmm_sleep_predict(features_input, kmeans, hmc):
    # normalization
    clusters = ['1', '2', '3', '4', '5', '6', '7', '8', '9', '9.2']

    features = features_input
    observations = kmeans.predict(features)
    observations = [clusters[i] for i in observations]

    # Uncover most likely sequence
    hmm_seq = hmc.uncover(observations)
    # hmm_terms = {'1NonREM': 0, '2NonREM': 0, '3NonREM': 2, '4REM': 3}
    hmm_terms = {'1NonREM': 1, '2NonREM': 2, '3NonREM': 3, '4REM': 0}
    hmm_stages = [hmm_terms[i] for i in hmm_seq]
    return hmm_stages



if __name__ == '__main__':
    # =====================
    # Sample calculation
    # =====================
    # K-Means Path
    kmeans, hmc, chosen_features, clusters = HMM_load_model()

    print('model loaded')

