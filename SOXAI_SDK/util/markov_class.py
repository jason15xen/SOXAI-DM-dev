import numpy as np
import pandas as pd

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
        t=1
        while (t<length+1):
            prb = self.T.values[self.states.index(s_history[t-1]),:] #probability of future state given current state
            obs = (prb @ self.E.values).reshape(1,5)
            s_history[t] = str(np.random.choice(self.states, p=prb.flatten()))
            o_history[t] = str(np.random.choice(self.observables, p=obs.flatten()))
            
            while (o_history[t] == self.observables[4] and t != length):
                o_history[t] = str(np.random.choice(self.observables,p=obs.flatten()))
                
            while ((s_history[t] == self.states[9] and t != length) ):
                s_history[t] = str(np.random.choice(self.states, p=prb.flatten()))
                #rerun if end is predicted before the last position, or if bleeding is predicted after bleeding period            
            t += 1 
        return o_history, s_history


class HiddenMarkovChain_Uncover(HiddenMarkovChain_Simulation):
    def _alphas(self, observations: list) -> np.ndarray:
        alphas = np.zeros((len(observations), len(self.states)))
        alphas[0, :] = self.pi.values * self.E[observations[0]].T
        for t in range(1, len(observations)):
            alphas[t, :] = (alphas[t - 1, :] @ self.T.values) * self.E[observations[t]].T
        return alphas
    
    def _betas(self, observations: list) -> np.ndarray:
        betas = np.zeros((len(observations), len(self.states)))
        betas[-1,:] = 1
        
        for t in range(len(observations) - 2, -1, -1):
              betas[t, :] = (self.T.values @ (self.E[observations[t + 1]] * betas[t + 1, :].reshape(-1, 1))).reshape(1, -1)
        return betas
 
    def uncover(self, observations: list) -> list:
        '''Uncover the most probable sequence of states.'''
        
        alphas = self._alphas(observations)
        betas = self._betas(observations)
        alpha_bet = alphas * betas
        maxargs = alpha_bet.argmax(axis=1) #most likely state for each day
        
        state5 = alpha_bet[:,4].tolist() #column 4 is the ovulation column
        day = state5.index(max(state5))  #the maximum of column 4 is the most likely day of ovulation
        maxargs[day] = 4 #thus, override the maxargs array for that day where ovulation occurs
        
        if not all(num == 0 for num in state5):
            #Uncertainty
            sums = sum(state5)
            uncertainty = np.std([i/sums for i in state5])
        else:
            uncertainty = 2
    
        #If we are interested in the sequence of states for each day:        
        #Forward-backward algorithm
        states = ['1hM',"2lM","3lE","4hE","5Ovu","6Rise","7hP","8Ep","9.0lP","9.9end"]
        chain_dict = {"1hM": ["1hM","2lM"], "2lM" : ["2lM","3lE"] , "3lE":["3lE","4hE"],
                      "4hE":["3lE","4hE","5Ovu"],"5Ovu":["6Rise","7hP"],"6Rise":["6Rise","7hP"],
                      "7hP":["7hP","8Ep","9.0lP","9.9end"],"8Ep":["7hP","8Ep","9.0lP"],
                      "9.0lP":["9.0lP","9.9end"],"9.9end":["9.9end"]}
        chain_dict_rev = {"1hM":["1hM"], "2lM":["1hM","2lM"], "3lE":["2lM","3lE","4hE"],"4hE":["3lE","4hE"],
                        "5Ovu":["4hE"], "6Rise":["5Ovu","6Rise"], "7hP":["5Ovu","6Rise","7hP","8Ep"],
                        "8Ep":["7hP","8Ep"],"9.0lP":["7hP","8Ep","9.0lP"], "9.9end":["7hP","9.0lP","9.9end"]}
        
        for i in range(day-1,-1,-1): #from start to ovulation day (backwards)
            prev = chain_dict_rev[states[maxargs[i + 1]]]
            if states[maxargs[i]] not in prev:
                a = []
                for ii in prev:
                    a.append(alpha_bet[i, states.index(ii)])
                maxargs[i] = states.index(prev[a.index(max(a))]) #append possible state of highest probability 
        
        for i in range(day + 1,len(maxargs)): #from ovulation day to end (forward)
            nex = chain_dict[states[maxargs[i - 1]]]
            a = []
            for ii in nex:
                a.append(alpha_bet[i,states.index(ii)])
            maxargs[i] = states.index(nex[a.index(max(a))]) #append possible state of highest probability
        
        return list(map(lambda x: self.states[x], maxargs)), uncertainty
    

#For training of the model 
#Not used right now, but the code works if we end up needing it:
class HiddenMarkovLayer(HiddenMarkovChain_Uncover):
    def _digammas(self, observations: list) -> np.ndarray:
        L, N = len(observations), len(self.states)
        digammas = np.zeros((L - 1, N, N))

        alphas = self._alphas(observations)
        betas = self._betas(observations)
        score = self.score(observations)
        for t in range(L - 1):
            P1 = (alphas[t, :].reshape(-1, 1) * self.T.values)
            P2 = self.E[observations[t + 1]].T * betas[t + 1].reshape(1, -1)
            digammas[t, :, :] = P1 * P2 / score
        return digammas


class HiddenMarkovModel:
    def __init__(self, hml: HiddenMarkovLayer):
        self.layer = hml
        self._score_init = 0
        self.score_history = []

    @classmethod
    def initialize(cls, states: list, observables: list):
        layer = HiddenMarkovLayer.initialize(states, observables)
        return cls(layer)

    def update(self, observations: list) -> float:
        alpha = self.layer._alphas(observations)
        beta = self.layer._betas(observations)
        digamma = self.layer._digammas(observations)
        score = alpha[-1].sum()
        gamma = alpha * beta / score 

        L = len(alpha)
        obs_idx = [self.layer.observables.index(x) \
                  for x in observations]
        capture = np.zeros((L, len(self.layer.states), len(self.layer.observables)))
        for t in range(L):
            capture[t, :, obs_idx[t]] = 1.0

        #pi = gamma[0] #pi does not update
        T = digamma.sum(axis=0) / gamma[:-1].sum(axis=0).reshape(-1, 1)
        E = (capture * gamma[:, :, np.newaxis]).sum(axis=0) / gamma.sum(axis=0).reshape(-1, 1)
        
        self.layer.pi = ProbabilityVector({'1hM':0.5,"2lM":0.5,"3lE":0,"4hE":0,"5Ovu":0,"6Rise":0,"7hP":0,"8Ep":0,"9.0lP":0,"9.9end":0})
        self.layer.T = ProbabilityMatrix.from_numpy(T, self.layer.states, self.layer.states)
        self.layer.E = ProbabilityMatrix.from_numpy(E, self.layer.states, self.layer.observables)
            
        return score

    def train(self, observations: list, epochs: int, tol=None):
        self._score_init = 0
        self.score_history = (epochs + 1) * [0]
        early_stopping = isinstance(tol, (int, float))

        for epoch in range(1, epochs + 1):
            score = self.update(observations)
            print("Training... epoch = {} out of {}, score = {}.".format(epoch, epochs, score))
            if early_stopping and abs(self._score_init - score) / score < tol:
                print("Early stopping.")
                break
            self._score_init = score
            self.score_history[epoch] = score


class ProbabilityVector:
    def __init__(self, probabilities: dict):
        try:
            states = probabilities.keys() #We will have 10 states 
            probs  = probabilities.values()
            assert len(states) == len(probs), "The probabilities must match the states."
            assert len(states) == len(set(states)), "The states must be unique."
            assert abs(sum(probs) - 1.0) < 1e-12, "The probabilities must sum up to 1."
            assert len(list(filter(lambda x: 0 <= x <= 1, probs))) == len(probs), "The probabilities must be numbers in the interval of [0, 1]."
            
            self.states = sorted(probabilities)
            self.values = np.array(list(map(lambda x: 
                probabilities[x], self.states))).reshape(1, -1)
        except AssertionError:
            raise TempValueError
        
    @classmethod
    def initialize(cls, states: list):
        size = len(states)
        rand = np.random.rand(size) / (size**2) + 1 / size
        rand /= rand.sum(axis=0)
        return cls(dict(zip(states, rand)))
    
    @classmethod
    def from_numpy(cls, array: np.ndarray, states: list):
        return cls(dict(zip(states, list(array))))

    @property
    def dict(self):
        return {k:v for k, v in zip(self.states, list(self.values.flatten()))}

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
        assert len(set([str(x.states) for x in prob_vec_dict.values()])) == 1,  "All internal states of all the vectors must be identical."
        assert len(prob_vec_dict.keys()) == len(set(prob_vec_dict.keys())), "All observables must be unique."

        self.states      = sorted(prob_vec_dict)
        self.observables = prob_vec_dict[self.states[0]].states
        self.values      = np.stack([prob_vec_dict[x].values \
                           for x in self.states]).squeeze() 

    @classmethod
    def initialize(cls, states: list, observables: list):
        size = len(states)
        rand = np.random.rand(size, len(observables)) \
             / (size**2) + 1 / size
        rand /= rand.sum(axis=1).reshape(-1, 1)
        aggr = [dict(zip(observables, rand[i, :])) for i in range(0,len(states))]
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


class TempValueError(Exception):
    pass
