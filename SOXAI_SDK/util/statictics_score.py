import numpy as np
import statistics
from scipy import stats

def confidence_score(Unc_temp_seq, Temperature_obs,w_d):   
    '''Returns the confidence score of the uncovered temperature sequence.'''
    
    #Parameter CT:
    ov_index = Unc_temp_seq.index('5Ovu')
    min_index = max(ov_index - 3,0)
    max_index = min(ov_index + 3,len(Unc_temp_seq) - 1)
    leng = max_index-min_index + 1
    
    x = np.linspace(-leng/2, leng/2, leng)
    mu, sigma = 0, 2 # mean and standard deviation, chosen from the paper
    normalized_distribution = stats.norm.pdf(x, mu, sigma)
    CT = 0; ii = 0
    for i in range(min_index,max_index + 1):
        B_d = 1
        if Temperature_obs[i] == '1NA': B_d = 0
        CT += B_d * normalized_distribution[ii]; ii += 1
                   
    #Parameter CWT:
    if w_d != []:
        CWT = statistics.mean(w_d)
        #Confidence score:
        CS = round((CT+CWT + 1)/3,2)
    else: CS = 0.0

    return CS
