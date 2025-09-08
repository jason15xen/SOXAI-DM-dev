# New Version
#---------------------------------------------------------------------------
    # Updates: 
    # soxai_wakeup_data (dailyprod data for wakeup and bedtimes)
    # We can directly extract the wakeup and bedtimes (no calculations needed)
    # soxai_wakeup_data is used in addition to soxai_period_data and soxai_temp_data 
#---------------------------------------------------------------------------
#Modules import
#---------------------------------------------------------------------------
import datetime 
import numpy as np
import pandas as pd
from scipy import stats
import math
import statistics
from .util.markov_class import HiddenMarkovChain_Uncover, ProbabilityVector, ProbabilityMatrix, TempValueError
from .util.statictics_score import confidence_score
from .util.filter import my_data, my_find, wakeup_temp
from bisect import bisect_left, bisect_right
from statistics import StatisticsError

menstrual_state_flg_converter = {
    "period_flow": {
        "1NA": 1,
        "2High": 2,
        "3Medi": 3,
        "4Li": 4,
        "5sp": 5,
        "6end": 6
    },
    "uncovered_sequence": {
        "1hM": 1,
        "2lM": 2,
        "3lE": 3,
        "4hE": 4,
        "5Ovu": 5,
        "6Rise": 6,
        "7hP": 7,
        "8Ep": 8,
        "9.0lP": 9,
        "9.9end": 10
    },
    "temperature_observed": {
        "1NA": 1,
        "2Low": 2,
        "3Mid": 3,
        "4High": 4,
        "5End": 5
    }
}








#---------------------------------------------------------------------------
#Main Functions
#---------------------------------------------------------------------------

def initialize_output(soxai_period_data):
    '''Initializing the first output csv file for the user.
        Excludes the current cycle (which will be incomplete).'''
        
    if 'CSV_file' not in locals() : #if the output csv is not generated (first time prediction)
        
        #Initial values:
        input_cycle_length = soxai_period_data['input_cycle_length'][0]
        input_period_length = soxai_period_data['input_period_length'][0]
        d = {'cycle_number': [0], 'calendar_dates': [0], 'period_flow':['6end'], "cycle_length":[input_cycle_length],"period_length": [input_period_length], "average_cycle_length":[input_cycle_length], "uncovered_sequence":['PERIOD']}
        CSV_file = pd.DataFrame(data = d)
    if 'Temp_Matrixr' not in locals() :
         Temp_Matrixr=np.array([[0,0,0,0,1], [0,0,0,0,1], [0,0,0,0,1], [0,0,0,0,1], [0,0,0,0,1], [0,0,0,0,1], [0,0,0,0,1], [0,0,0,0,1], [0,0,0,0,1], [0,0,0,0,1]])
         
    return CSV_file, Temp_Matrixr


def array_to_ProbabilityMatrix(myArray):
    '''Converts an array to a probability matrix'''
    
    my_dict = {}; temperature_probabilities = {}
    keys = ['1NA', '2Low','3Mid','4High','5End']
    for i in range(len(myArray)):
        for ii in range(len(keys)):
            my_dict[keys[ii]] = myArray[i][ii]
        temperature_probabilities["v"+str(i + 1)] = ProbabilityVector(my_dict)
        my_dict = {}
        
    Temp_Matrixr = ProbabilityMatrix({'1hM' : temperature_probabilities["v1"],'2lM' : temperature_probabilities["v2"], '3lE' : temperature_probabilities["v3"], '4hE' : temperature_probabilities["v4"], '5Ovu' : temperature_probabilities["v5"], '6Rise' : temperature_probabilities["v6"], '7hP' : temperature_probabilities["v7"], '8Ep' : temperature_probabilities["v8"],'9.0lP' : temperature_probabilities["v9"], '9.9end' : temperature_probabilities["v10"]})
    return Temp_Matrixr


def convert_to_hmm(intensity_list):
    '''Convert user input to HMM terms for predictions.'''
    hmm_terms = []
    for i in intensity_list:
        if i.lower() == "light": hmm_terms.append("4Li")
        elif i.lower() =="medium":hmm_terms.append("3Medi")
        elif i.lower() =="high" or i.lower()=='heavy' : hmm_terms.append("2High")
        elif i.lower() =="spotting": hmm_terms.append("5sp")
    
    return hmm_terms
    

def transition_probabilities():
    '''Define bleeding probability transition matrix (from research paper).
        10 states in the menstrual cycle.
        # HM: Heavy/medium bleeding, first day of menstruation
        # LM: Light bleeding, end of menstruation
        # LE: Low estrogen, early follicular state
        # HE: High estrogen + stretchable cervical mucus, late follicular phase
        # Ovu: Ovulation, 1 day only
        # Rise: Progesterone rise
        # HP: Progesterone high
        # EP: Estrogen peak, small cervical mucus production
        # LP: Low progesterone, no mucus, drop in temp
        # E: end state, probability 1 '''
    bleeding_probabilities = {}
    bleeding_probabilities["p1"] = ProbabilityVector({'1hM':0.5,'2lM':0.5,'3lE':0,'4hE':0,'5Ovu':0,'6Rise':0,'7hP':0,'8Ep':0,'9.0lP':0,'9.9end':0})
    bleeding_probabilities["p2"] = ProbabilityVector({'1hM':0,'2lM':0.5,'3lE':0.5,'4hE':0,'5Ovu':0,'6Rise':0,'7hP':0,'8Ep':0,'9.0lP':0,'9.9end':0})
    bleeding_probabilities["p3"] = ProbabilityVector({'1hM':0,'2lM':0,'3lE':0.5,'4hE':0.5,'5Ovu':0,'6Rise':0,'7hP':0,'8Ep':0,'9.0lP':0,'9.9end':0})
    bleeding_probabilities["p4"] = ProbabilityVector({'1hM':0,'2lM':0,'3lE':1/3,'4hE':1/3,'5Ovu':1/3,'6Rise':0,'7hP':0,'8Ep':0,'9.0lP':0,'9.9end':0})
    bleeding_probabilities["p5"] = ProbabilityVector({'1hM':0,'2lM':0,'3lE':0,'4hE':0,'5Ovu':0,'6Rise':0.5,'7hP':0.5,'8Ep':0,'9.0lP':0,'9.9end':0})
    bleeding_probabilities["p6"] = ProbabilityVector({'1hM':0,'2lM':0,'3lE':0,'4hE':0,'5Ovu':0,'6Rise':0.4,'7hP':0.6,'8Ep':0,'9.0lP':0,'9.9end':0})
    bleeding_probabilities["p7"] = ProbabilityVector({'1hM':0,'2lM':0,'3lE':0,'4hE':0,'5Ovu':0,'6Rise':0,'7hP':0.55,'8Ep':0.2,'9.0lP':0.2,'9.9end':0.05})
    bleeding_probabilities["p8"] = ProbabilityVector({'1hM':0,'2lM':0,'3lE':0,'4hE':0,'5Ovu':0,'6Rise':0,'7hP':0.35,'8Ep':0.3,'9.0lP':0.35,'9.9end':0})
    bleeding_probabilities["p9"] = ProbabilityVector({'1hM':0,'2lM':0,'3lE':0,'4hE':0,'5Ovu':0,'6Rise':0,'7hP':0,'8Ep':0,'9.0lP':0.5,'9.9end':0.5})
    bleeding_probabilities["p10"] = ProbabilityVector({'1hM':0,'2lM':0,'3lE':0,'4hE':0,'5Ovu':0,'6Rise':0,'7hP':0,'8Ep':0,'9.0lP':0,'9.9end':1})
    Trans_Matx=ProbabilityMatrix({'1hM' : bleeding_probabilities["p1"], '2lM' : bleeding_probabilities["p2"], '3lE' : bleeding_probabilities["p3"], '4hE' : bleeding_probabilities["p4"],'5Ovu' : bleeding_probabilities["p5"], '6Rise' : bleeding_probabilities["p6"], '7hP' : bleeding_probabilities["p7"], '8Ep' : bleeding_probabilities["p8"], '9.0lP' : bleeding_probabilities["p9"], '9.9end' : bleeding_probabilities["p10"]})
    return Trans_Matx


def temperature_weighing(Temperature_seq,Period_length):
    '''Each temperature must be weighed before classification.
        Less weight should be given to measurements during the period (menses)
        due to temperature fluctuations.'''
    
    #Only recorded temperatures (remove days of missing data)
    Temp_seq,ind = my_data(Temperature_seq)
    
    if len(Temp_seq) > 1: #need more than 1 day of data for predictions
        
        #Parameter pBd:
        pBd = []
        for d in range(len(Temperature_seq)):
            if d > Period_length - 1:
                pBd.append(0)
            elif d < Period_length - 1:
                pBd.append(0.5)
            elif d == Period_length - 1:
                pBd.append(0.25)    
                
        #Parameter pOd:
        diff_d = [abs(Temp_seq[0] - Temp_seq[1])]
        for d in range(1,len(Temp_seq) - 1):
            prev = abs(Temp_seq[d - 1] - Temp_seq[d])
            nex = abs(Temp_seq[d] - Temp_seq[d + 1])
            diff_d.append(max(prev,nex))
        prev = abs(Temp_seq[-1] - Temp_seq[-2])
        diff_d.append(prev)
        dt = 2 * max(max(diff_d),0.5)
        p0d = [x/dt for x in diff_d]
        
        #Parameter pTd:
        C = math.log(0.95 / 0.05)
        T_M = statistics.median(Temp_seq)
        pTd = [0.5/(1 + math.exp(-2*C/1.8*(abs(T_d - T_M)-1))) for T_d in Temp_seq]
        
        for i in ind:
            p0d.insert(i,1); 
            pTd.insert(i,1)
        
        #Temperature weights:
        w_d = []    
        for i in range(len(pTd)):
            w_d.append((1 - pTd[i])*(1 - pBd[i])*(1 - p0d[i]))
    else: w_d = []
            
    return w_d


def temperature_probabilities(Temperature_seq,Period_length):
    '''Temperature probability functions (PDF) for bleeding emissions.
        Defined in research paper.
        Temperature classification:
        1NA: No temperature
        2Low: Low temperature
        3Mid: Medium temperature
        4High: High temperature
        5End: End state'''
        
    #Temperature measurements are first given a weight, and only
    #measurements above 0.5 are considered to calculate the temp shift (DT)
    Temp = []; original_temp_seq = []
    w_d = temperature_weighing(Temperature_seq,Period_length)
    for i in range(len(w_d)):
        if w_d[i] > 0.5: 
            Temp.append(Temperature_seq[i])
        if w_d[i] != 0:
            original_temp_seq.append(Temperature_seq[i]) #remove 'NA' data
   
    if len(Temp) > 1:
        T_low = float(np.percentile(Temp,25)) #T_low:25th percentile of BBT
        T_high = float(np.percentile(Temp,80)) #T_high:80th percentile of BBT
        DT = T_high - T_low
        sd = DT/2; x_pdf = np.linspace(min(Temp),max(Temp),300)
        PDFS = {}
        PDFS['pdf1'] = stats.norm.pdf(x_pdf,T_low+DT/3,sd); PDFS['pdf2'] = stats.norm.pdf(x_pdf,T_low+DT/4,sd)
        PDFS['pdf3'] = stats.norm.pdf(x_pdf,T_low,sd); PDFS['pdf4'] = stats.norm.pdf(x_pdf,T_low,sd)
        PDFS['pdf5'] = stats.norm.pdf(x_pdf,T_low+DT/4,sd); PDFS['pdf6'] = stats.norm.pdf(x_pdf,T_high-DT/3,sd)
        PDFS['pdf7'] = stats.norm.pdf(x_pdf,T_high,sd); PDFS['pdf8'] = stats.norm.pdf(x_pdf,T_high-DT/3,sd)
        PDFS['pdf9'] = stats.norm.pdf(x_pdf,T_low+DT/3,sd); PDFS['pdf10'] = 0;
       
        Low = [abs(x-(T_low)) for x in x_pdf]; High = [abs(x-(T_high)) for x in x_pdf]
        low_index = Low.index(min(Low)); high_index = High.index(min(High))
         
        #Dictionary with states and probabilities
        #Temperature probabilities, as defined in paper
        temperature_probabilities = {}
        temperature_probabilities["v1"] = ProbabilityVector({'1NA':1-np.trapz(PDFS['pdf1'][0:len(PDFS['pdf1'])],x_pdf[0:len(x_pdf)]), '2Low':np.trapz(PDFS['pdf1'][0:low_index+1],x_pdf[0:low_index+1]), '3Mid':np.trapz(PDFS['pdf1'][low_index:high_index+1],x_pdf[low_index:high_index+1]),'4High':np.trapz(PDFS['pdf1'][high_index:len(PDFS['pdf1'])],x_pdf[high_index:len(x_pdf)]), '5End':0})
        temperature_probabilities["v2"] = ProbabilityVector({'1NA':1-np.trapz(PDFS['pdf2'][0:len(PDFS['pdf2'])],x_pdf[0:len(x_pdf)]), '2Low':np.trapz(PDFS['pdf2'][0:low_index+1],x_pdf[0:low_index+1]), '3Mid':np.trapz(PDFS['pdf2'][low_index:high_index+1],x_pdf[low_index:high_index+1]),'4High':np.trapz(PDFS['pdf2'][high_index:len(PDFS['pdf2'])],x_pdf[high_index:len(x_pdf)]), '5End':0})
        temperature_probabilities["v3"] = ProbabilityVector({'1NA':1-np.trapz(PDFS['pdf3'][0:len(PDFS['pdf3'])],x_pdf[0:len(x_pdf)]), '2Low':np.trapz(PDFS['pdf3'][0:low_index+1],x_pdf[0:low_index+1]), '3Mid':np.trapz(PDFS['pdf3'][low_index:high_index+1],x_pdf[low_index:high_index+1]),'4High':np.trapz(PDFS['pdf3'][high_index:len(PDFS['pdf3'])],x_pdf[high_index:len(x_pdf)]), '5End':0})
        temperature_probabilities["v4"] = ProbabilityVector({'1NA':1-np.trapz(PDFS['pdf4'][0:len(PDFS['pdf4'])],x_pdf[0:len(x_pdf)]), '2Low':np.trapz(PDFS['pdf4'][0:low_index+1],x_pdf[0:low_index+1]), '3Mid':np.trapz(PDFS['pdf4'][low_index:high_index+1],x_pdf[low_index:high_index+1]),'4High':np.trapz(PDFS['pdf4'][high_index:len(PDFS['pdf4'])],x_pdf[high_index:len(x_pdf)]), '5End':0})
        temperature_probabilities["v5"] = ProbabilityVector({'1NA':1-np.trapz(PDFS['pdf5'][0:len(PDFS['pdf5'])],x_pdf[0:len(x_pdf)]), '2Low':np.trapz(PDFS['pdf5'][0:low_index+1],x_pdf[0:low_index+1]), '3Mid':np.trapz(PDFS['pdf5'][low_index:high_index+1],x_pdf[low_index:high_index+1]),'4High':np.trapz(PDFS['pdf5'][high_index:len(PDFS['pdf5'])],x_pdf[high_index:len(x_pdf)]), '5End':0}) 
        temperature_probabilities["v6"] = ProbabilityVector({'1NA':1-np.trapz(PDFS['pdf6'][0:len(PDFS['pdf6'])],x_pdf[0:len(x_pdf)]), '2Low':np.trapz(PDFS['pdf6'][0:low_index+1],x_pdf[0:low_index+1]), '3Mid':np.trapz(PDFS['pdf6'][low_index:high_index+1],x_pdf[low_index:high_index+1]),'4High':np.trapz(PDFS['pdf6'][high_index:len(PDFS['pdf6'])],x_pdf[high_index:len(x_pdf)]), '5End':0})
        temperature_probabilities["v7"] = ProbabilityVector({'1NA':1-np.trapz(PDFS['pdf7'][0:len(PDFS['pdf7'])],x_pdf[0:len(x_pdf)]), '2Low':np.trapz(PDFS['pdf7'][0:low_index+1],x_pdf[0:low_index+1]), '3Mid':np.trapz(PDFS['pdf7'][low_index:high_index+1],x_pdf[low_index:high_index+1]),'4High':np.trapz(PDFS['pdf7'][high_index:len(PDFS['pdf7'])],x_pdf[high_index:len(x_pdf)]), '5End':0})
        temperature_probabilities["v8"] = ProbabilityVector({'1NA':1-np.trapz(PDFS['pdf8'][0:len(PDFS['pdf8'])],x_pdf[0:len(x_pdf)]), '2Low':np.trapz(PDFS['pdf8'][0:low_index+1],x_pdf[0:low_index+1]), '3Mid':np.trapz(PDFS['pdf8'][low_index:high_index+1],x_pdf[low_index:high_index+1]),'4High':np.trapz(PDFS['pdf8'][high_index:len(PDFS['pdf8'])],x_pdf[high_index:len(x_pdf)]), '5End':0}) 
        temperature_probabilities["v9"] = ProbabilityVector({'1NA':1-np.trapz(PDFS['pdf9'][0:len(PDFS['pdf9'])],x_pdf[0:len(x_pdf)]), '2Low':np.trapz(PDFS['pdf9'][0:low_index+1],x_pdf[0:low_index+1]), '3Mid':np.trapz(PDFS['pdf9'][low_index:high_index+1],x_pdf[low_index:high_index+1]),'4High':np.trapz(PDFS['pdf9'][high_index:len(PDFS['pdf9'])],x_pdf[high_index:len(x_pdf)]), '5End':0}) 
        temperature_probabilities["v10"] = ProbabilityVector({'1NA':0, '2Low':0, '3Mid':0,'4High':0, '5End':1})
        Temp_Matx = ProbabilityMatrix({'1hM':temperature_probabilities["v1"],'2lM':temperature_probabilities["v2"],'3lE':temperature_probabilities["v3"],'4hE':temperature_probabilities["v4"],'5Ovu':temperature_probabilities["v5"],'6Rise':temperature_probabilities["v6"],'7hP':temperature_probabilities["v7"],'8Ep':temperature_probabilities["v8"],'9.0lP':temperature_probabilities["v9"],'9.9end':temperature_probabilities["v10"]})
        
    else:
        Temp_Matx, T_low, T_high = 0, 0, 0

    return Temp_Matx, T_low, T_high,w_d
    

def temperature_observations(Calendar_dates,Temperature_seq, T_low, T_high):
    '''Generates temperature observation list based on temperatures obtained from ring.'''
    #To avoid too early predictions:
    Temperature_obs = ['1NA'] * len(Calendar_dates) 
    Temperature_obs[-1] = '5End'
    
    for i in range(0, len(Temperature_seq)):
        if Temperature_seq[i] != '1NA':
               if Temperature_seq[i] < T_low: Temperature_obs[i] = '2Low'
               elif T_low <= Temperature_seq[i] <= T_high: Temperature_obs[i] = '3Mid'
               elif Temperature_seq[i] > T_high: Temperature_obs[i] = '4High'
    
    Temperature_obs[-1:] = ['5End'] #for complete cycles only
    
    return Temperature_obs


def dataframe_complete_cycles(new_cycles,soxai_period_data,soxai_temp_data,soxai_wakeup_data,Temp_Matrixr):
    '''Create a new dataframe (matrix) for completed cycles.
        These cycles have fixed data because the cycle is completed, and no new temperature data is added.'''
    
    #Convert str dates to datetime
    soxai_period_data['date_of_menstruation'] = pd.to_datetime(soxai_period_data['date_of_menstruation'])
        
    #Convert str Blood flow intensity to HMM terms
    hmm_terms = convert_to_hmm(soxai_period_data['blood_flow_intensity'].tolist())
        
    #Initial values:
    cycle_numbers = soxai_period_data['cycle_number'].tolist()

    #For CSV file
    cal_column = [];  cyc_len_col = []; period_len_col = []; period_flow = [];
    cycle_num = []; temp_sequence = []; temp_obs = []; uncertain = []; confidence = []
    times = list(soxai_temp_data['_time'])
    times = pd.to_datetime(times, utc=True)
    for i in new_cycles[0:-1]:  #for every past completed cycle - exclude most recent
        Period_days = cycle_numbers.count(i)
        ind2 = cycle_numbers.index(i)
        ind1 = cycle_numbers.index(i + 1)
        cyc_l = (soxai_period_data['date_of_menstruation'][ind1]-soxai_period_data['date_of_menstruation'][ind2]).days
        # In case of menstrual_period_overlap
        if cyc_l < Period_days: raise ValueError
        Period_flow = ['1NA'] * int(cyc_l)
        Period_flow[0:Period_days] = hmm_terms[ind2:ind1]
        Period_flow[-1] = '6end'
        Cycle_length = cyc_l
        Period_length = Period_days
        Calendar_dates = [soxai_period_data['date_of_menstruation'][ind2]]
        for ii in range(cyc_l - 1): 
            Calendar_dates.append(Calendar_dates[-1] + datetime.timedelta(1))
        start_date = soxai_period_data['date_of_menstruation'][ind2].tz_localize('UTC')
        end_date = soxai_period_data['date_of_menstruation'][ind1].tz_localize('UTC') # at midnight so we can include it in the cutoff
        from datetime import timedelta
        # (1) Wakeup data
        soxai_wakeup_data['_time'] = pd.to_datetime(soxai_wakeup_data['_time'])
        start_index = bisect_left(soxai_wakeup_data['_time'], start_date)  # find closest 
        end_index = bisect_right(soxai_wakeup_data['_time'], end_date)
        cycle_wakeup = soxai_wakeup_data.iloc[start_index:end_index].copy()
        cycle_wakeup.reset_index(drop=True, inplace=True)
        # Ensure data exists for the given cycle
        if len(cycle_wakeup) != 0:
            first_bedtime = cycle_wakeup['_time'].iloc[0] + timedelta(minutes = float(cycle_wakeup['sleep_start_time_offset_mins'].iloc[0]) )
            last_wakeup = cycle_wakeup['_time'].iloc[-1] + timedelta(minutes = float(cycle_wakeup['sleep_end_time_offset_mins'].iloc[-1]) )
            # (2) Temperature data
            start_index = bisect_left(times, first_bedtime)  # find closest 
            end_index = bisect_right(times, last_wakeup)
            cycle_temp = soxai_temp_data.iloc[start_index:end_index].copy()
            cycle_temp.reset_index(drop=True, inplace=True)
            try: 
                sleep_temp_max, sleep_temp_med = wakeup_temp(cycle_temp, cycle_wakeup)  # Keep only the best predictions between max and median temps
                Unc_temp_seq, Temperature_obs, Temp_Matrixr, uncertainty, w_d, confident = evaluate_predictions(sleep_temp_max, sleep_temp_med, Calendar_dates,Period_flow,Period_length,Temp_Matrixr)
            except Exception: # no user data for the whole cycle
                Unc_temp_seq = [np.nan] * Cycle_length
                Temperature_obs = [np.nan] * Cycle_length
                uncertainty = 2 # bad 
                confident = 0 
        else:
            Unc_temp_seq = [np.nan] * Cycle_length
            Temperature_obs = [np.nan] * Cycle_length
            uncertainty = 2 # bad 
            confident = 0 
        cal_column += Calendar_dates
        cyc_len_col += [Cycle_length] * Cycle_length
        uncertain += [uncertainty] * Cycle_length
        confidence += [confident] * Cycle_length
        period_len_col += [Period_length] * Cycle_length
        period_flow += Period_flow
        cycle_num += [i] * Cycle_length
        temp_sequence += Unc_temp_seq
        temp_obs += Temperature_obs
    df = output_csv(cal_column,cyc_len_col,period_len_col,period_flow,cycle_num,temp_sequence,temp_obs,uncertain,confidence)
    return df, Temp_Matrixr


def output_csv(cal_column,cyc_len_col,period_len_col,period_flow,cycle_num,temp_sequence,temp_obs,uncertain,confidence):
    '''Formats the output csv file for the user.'''
        
    d = {'cycle_number': cycle_num, 'calendar_dates': cal_column, 'period_flow':period_flow, "cycle_length":cyc_len_col,"period_length": period_len_col,"temperature_observed":temp_obs,"uncovered_sequence":temp_sequence,"confidence":confidence, "uncertainty":uncertain}
    df = pd.DataFrame(data=d)
    return df
 

def dataframe_partial_cycles(new_cycles,soxai_period_data_copy,soxai_temp_data, soxai_wakeup_data, CSV_file,Temp_Matrixr):
    '''Create new dataframes for partial cycles (the current cycle is not complete).
        The current cycle is incomplete cycles and predictions must be updated as new days of temperature data are added.'''
        
    #Convert str dates to datetime
    soxai_period_data_copy['date_of_menstruation'] = pd.to_datetime(soxai_period_data_copy['date_of_menstruation'])
    
    #Convert str Blood flow intensity to HMM terms
    hmm_terms = convert_to_hmm(soxai_period_data_copy['blood_flow_intensity'].tolist())
    
    #Initial values:
    cycle_numbers = soxai_period_data_copy['cycle_number'].tolist()
    i = new_cycles[0]
    Period_length = cycle_numbers.count(i)
    ind2 = 0
    if CSV_file['calendar_dates'].iloc[-1] == 0 or pd.Timestamp(CSV_file['calendar_dates'].iloc[-1])<=soxai_period_data_copy['date_of_menstruation'].iloc[0]+datetime.timedelta(int(CSV_file['average_cycle_length'].iloc[-1])):
        cyc_l = int(CSV_file['average_cycle_length'].iloc[-1])
    else:
        cyc_l = int((CSV_file['calendar_dates'].iloc[-1]-soxai_period_data_copy['date_of_menstruation'].iloc[0]).days+1)
    Period_flow = ['1NA'] * int(cyc_l)
    Period_flow[0:Period_length] = hmm_terms
    Cycle_length = [cyc_l] * cyc_l
    period_length = [Period_length] * cyc_l
    Calendar_dates = [soxai_period_data_copy['date_of_menstruation'].iloc[ind2]]
    for ii in range(cyc_l - 1): 
        Calendar_dates.append(Calendar_dates[-1]+datetime.timedelta(1))
    from datetime import timedelta
    start_date = soxai_period_data_copy['date_of_menstruation'].iloc[ind2].tz_localize('UTC')
    # (1) Wakeup data
    soxai_wakeup_data['_time'] = pd.to_datetime(soxai_wakeup_data['_time'])
    start_index = bisect_left(soxai_wakeup_data['_time'], start_date)  # find closest 
    end_index = len(soxai_wakeup_data) # go to the end since this is the current cycle
    cycle_wakeup = soxai_wakeup_data.iloc[start_index:end_index].copy()
    cycle_wakeup.reset_index(drop=True, inplace=True)
    # Ensure data exists for the given cycle
    if len(cycle_wakeup) != 0 : 
        first_bedtime = cycle_wakeup['_time'].iloc[0] + timedelta(minutes = float(cycle_wakeup['sleep_start_time_offset_mins'].iloc[0]) )
        last_wakeup = cycle_wakeup['_time'].iloc[-1] + timedelta(minutes = float(cycle_wakeup['sleep_end_time_offset_mins'].iloc[-1]) )
        # (2) Temperature data
        soxai_temp_data['_time'] = pd.to_datetime(soxai_temp_data['_time'], utc=True)
        times = list(soxai_temp_data['_time'] - pd.to_timedelta(soxai_temp_data['utc_offset_mins'], unit='minutes'))
        start_index = bisect_left(times, first_bedtime)  # find closest 
        end_index = bisect_right(times, last_wakeup)
        cycle_temp = soxai_temp_data.iloc[start_index:end_index].copy()
        cycle_temp.reset_index(drop=True, inplace=True) 
        try: 
            sleep_temp_max, sleep_temp_med = wakeup_temp(cycle_temp, cycle_wakeup)  # Keep only the best predictions between max and median temps
            Unc_temp_seq, Temperature_obs, Temp_Matrixr, uncertainty, w_d, confident = evaluate_predictions(sleep_temp_max, sleep_temp_med, Calendar_dates,Period_flow,Period_length,Temp_Matrixr)
        except Exception: # no user data for the whole current cycle
            Unc_temp_seq = [np.nan] * Cycle_length[0]
            Temperature_obs = [np.nan] * Cycle_length[0]
            uncertainty = 2 # bad 
            confident = 0 
    else:
        Unc_temp_seq = [np.nan] * Cycle_length[0]
        Temperature_obs = [np.nan] * Cycle_length[0]
        uncertainty = 2 # bad 
        confident = 0 
    confidence = [confident] * cyc_l
    uncertain = [uncertainty] * cyc_l
    df = output_csv(Calendar_dates,Cycle_length,period_length,Period_flow,i,Unc_temp_seq,Temperature_obs,uncertain,confidence)
    return df, Temp_Matrixr

def complete_cycle_predictions(sleep_temp, Calendar_dates,Period_flow,Period_length,Temp_Matrixr):
    '''Ovulation predictions for past cycles, that are completed. 
        Useful for the beta testing, when we receive many past cycles' data at once.'''
    
    temp_list = sleep_temp['temp_value'].tolist()
    temp_dates = sleep_temp['date'].tolist()

    d1 = Calendar_dates[0]
    d2 = Calendar_dates[-1]
    overlap = []
    while len(temp_dates) != 0 and temp_dates[0] < d1:
        temp_dates.pop(0); temp_list.pop(0)
    while len(temp_dates) != 0 and d1 <= temp_dates[0] <= d2 :
        overlap.append(temp_dates[0])
        temp_dates.pop(0)     
        
    Temperature_seq = ['1NA'] * len(Calendar_dates)
    
    for ii in overlap:    
        Temperature_seq[Calendar_dates.index(ii)] = temp_list[0]
        temp_list.pop(0)
    iii = 0
    
    Temp_Matrix, T_low, T_high, w_d = temperature_probabilities(Temperature_seq,Period_length)
    
    Rest = 1
    if Temp_Matrix == 0:
        Temp_Matrix = Temp_Matrixr; Rest = 0
    else: Temp_Matrixr = Temp_Matrix
    
    pi = ProbabilityVector({'1hM':1,"2lM":0,"3lE":0,"4hE":0,"5Ovu":0,
                          "6Rise":0,"7hP":0,"8Ep":0,"9.0lP":0,"9.9end":0})
    Trans_Matrix = transition_probabilities()  
    
    Temperature_obs = temperature_observations(Calendar_dates,Temperature_seq, T_low, T_high)
    hmc_temp = HiddenMarkovChain_Uncover(Trans_Matrix, Temp_Matrix, pi)
    Unc_temp_seq,uncertainty = hmc_temp.uncover(Temperature_obs[iii:None])
    
    if Rest == 0:
        uncertainty = 2 # Do not trust the prediction

    return Unc_temp_seq, Temperature_obs, Temp_Matrixr, uncertainty, w_d


def evaluate_predictions(sleep_temp_max, sleep_temp_median, Calendar_dates,Period_flow,Period_length,Temp_Matrixr):
    '''Evaluates the predictions for max and median temperatures 
        and returns the best prediction of temperature selection. 
        We noticed that higher confidence score generally gives the best prediction
        when dates are close to each other'''

    try:
        # Maximum temp predictions
        Unc_temp_seq_x, Temperature_obs_x, Temp_Matrixr_x, uncertainty_x, w_d_x = complete_cycle_predictions(sleep_temp_max,Calendar_dates,Period_flow,Period_length,Temp_Matrixr)
        confident_x = confidence_score(Unc_temp_seq_x, Temperature_obs_x,w_d_x)

        # Median temp predictions
        Unc_temp_seq_n, Temperature_obs_n, Temp_Matrixr_n, uncertainty_n, w_d_n = complete_cycle_predictions(sleep_temp_median,Calendar_dates,Period_flow,Period_length,Temp_Matrixr)
        confident_n = confidence_score(Unc_temp_seq_n, Temperature_obs_n,w_d_n)

        # Keep only the best predictions:

        ov_x = my_find(Unc_temp_seq_x, '5Ovu') # index of ovulation (day) for maximum
        ov_n = my_find(Unc_temp_seq_n,'5Ovu') # index of ovulation (day) for median

        if ov_x and ov_n: # If both max/med temps produce an ovulation prediction

            if abs(ov_x - ov_n) <= 5 and confident_n > confident_x : 
                # (1) If there are less than 5 days between predictions and median confidence score is higher: use median
                    Unc_temp_seq = Unc_temp_seq_n
                    Temperature_obs = Temperature_obs_n
                    Temp_Matrixr = Temp_Matrixr_n
                    uncertainty = uncertainty_n
                    w_d = w_d_n
                    confident = confident_n
            else:
                # (1) If there are less than 5 days between predictions and max confidence score is higher: use max
                # (2) If there are more than 5 days between predictions: use max
                # Explanation: One tester had abnormal median and mean temperatures, but max was fine.
                    Unc_temp_seq = Unc_temp_seq_x
                    Temperature_obs = Temperature_obs_x
                    Temp_Matrixr = Temp_Matrixr_x
                    uncertainty = uncertainty_x
                    w_d = w_d_x
                    confident = confident_x

        elif ov_x and not ov_n:
            # If only max temps generate a prediction: use max
                Unc_temp_seq = Unc_temp_seq_x
                Temperature_obs = Temperature_obs_x
                Temp_Matrixr = Temp_Matrixr_x
                uncertainty = uncertainty_x
                w_d = w_d_x
                confident = confident_x

        elif ov_n and not ov_x:
            # If only median temps generate a prediction: use median
            Unc_temp_seq = Unc_temp_seq_n
            Temperature_obs = Temperature_obs_n
            Temp_Matrixr = Temp_Matrixr_n
            uncertainty = uncertainty_n
            w_d = w_d_n  
            confident = confident_n
        
        else:
            Unc_temp_seq = Unc_temp_seq_x
            Temperature_obs = Temperature_obs_x
            Temp_Matrixr = Temp_Matrixr_x
            uncertainty = uncertainty_x
            w_d = w_d_x
            confident = confident_x
        return Unc_temp_seq, Temperature_obs, Temp_Matrixr, uncertainty, w_d, confident
    except TempValueError:
        # for this error, set temp = []
        sleep_temp = sleep_temp_max[:0]
        Unc_temp_seq, Temperature_obs, Temp_Matrixr, uncertainty, w_d = complete_cycle_predictions(sleep_temp,Calendar_dates,Period_flow,Period_length,Temp_Matrixr)
        confident = confidence_score(Unc_temp_seq, Temperature_obs,w_d)
        return Unc_temp_seq, Temperature_obs, Temp_Matrixr, uncertainty, w_d, confident


def parameter_reset(CSV_file, soxai_period_data):
    '''Defaults to the last cycle (incomplete) in the csv of predictions. 
        So past predictions of complete cycles do not have to be computed again.'''
    last_cyc_logged = CSV_file["cycle_number"].iloc[-1]
    last_period_flow = CSV_file["period_flow"].iloc[-1]
    
    cycle_numbers_set = list(set(soxai_period_data['cycle_number']))
    new_cycles = []; new_cycles += [i for i in cycle_numbers_set if (i == last_cyc_logged and last_period_flow != '6end') or i > last_cyc_logged]
    return new_cycles


def new_cycle_predictions(CSV_file,soxai_temp_data,soxai_period_data, soxai_wakeup_data, Temp_Matrixr): # updated
    '''Daily predictions for new cycles after initial inputs from user'''
    
    new_cycles = parameter_reset(CSV_file, soxai_period_data)
    soxai_period_data_copy = soxai_period_data.copy()
    
    #Two cases: newcycles=[1 item] and newcycles=[2 items]
    
    #Part 1: Past cycles
    if len(new_cycles) > 1: #assumes newcycles!=[], and for past cycles
            
        #delete useless data (data already predicted)
        idx = soxai_period_data['cycle_number'].tolist().index(new_cycles[0])
        soxai_period_data = soxai_period_data.drop(labels = range(0, idx), axis = 0).reset_index()
        soxai_period_data = soxai_period_data.drop(labels = 'index', axis = 1)

        #Get predictions for completed cycles
        df,Temp_Matrixr = dataframe_complete_cycles(new_cycles,soxai_period_data,soxai_temp_data,soxai_wakeup_data,Temp_Matrixr)
        
        #Calculate average cycle length (useful info)
        avg_cyc = int(len(df)/df['cycle_number'].iloc[-1])
        df["average_cycle_length"] = [avg_cyc] * len(df)
        
        #Delete past predictions for incomplete cycles if they exist, and re-update using new data
        cyc_num_list = CSV_file['cycle_number'].tolist()[::-1]
        i = 0
        while cyc_num_list[i] == new_cycles[0]: #search from the top (faster)
            i += 1
        CSV_file = CSV_file.drop(labels=range(len(CSV_file)-i, idx), axis=0) #delete previous predictions
        
        #Update new predictions
        CSV_file = pd.concat([CSV_file,df]).reset_index().drop(labels='index', axis=1)
       
        CSV_file = CSV_file.reset_index()  
        CSV_file = CSV_file.drop(labels='index', axis=1)
    
    #Part 2: Current cycle  
    new_cycles = parameter_reset(CSV_file, soxai_period_data)
    if new_cycles != []:  #assumes newcycles!=[], and for current cycle
        avg_cyc = CSV_file['average_cycle_length'].iloc[-1]
        
        #delete useless data (data already predicted)
        idx = soxai_period_data_copy['cycle_number'].tolist().index(new_cycles[-1])
        soxai_period_data_copy = soxai_period_data_copy.drop(labels=range(0, idx), axis=0).reset_index()
        soxai_period_data_copy = soxai_period_data_copy.drop(labels='index', axis=1)
            
        #Generate new prediction
        df2,Temp_Matrixr = dataframe_partial_cycles(new_cycles,soxai_period_data_copy,soxai_temp_data, soxai_wakeup_data, CSV_file,Temp_Matrixr)
        df2["average_cycle_length"] = [avg_cyc] * len(df2)
        
        #Delete past predictions if they exist for current incomplete cycle
        i = 0
        while CSV_file['cycle_number'].tolist()[::-1][i] == new_cycles[-1]: #search from the top (faster)
            i += 1
        CSV_file = CSV_file.drop(labels=range(len(CSV_file)-i, idx), axis=0) #delete previous predictions
        # delete initial value row of CSV_file. 
        if CSV_file['cycle_number'].iloc[0] == 0: 
            CSV_file=CSV_file.drop(labels=0, axis=0)
        #Update new predictions
        CSV_file = pd.concat([CSV_file,df2]).reset_index()  
        CSV_file = CSV_file.drop(labels='index', axis=1)

    return CSV_file,Temp_Matrixr.values


def ovulation_process(soxai_period_data, soxai_temp_data, soxai_wakeup_data):
    CSV_file,Temp_Matrixr = initialize_output(soxai_period_data)
    CSV_file,Temp_Matrixr = new_cycle_predictions(CSV_file, soxai_temp_data, soxai_period_data, soxai_wakeup_data, array_to_ProbabilityMatrix(Temp_Matrixr)) 
    CSV_file = CSV_file.replace(menstrual_state_flg_converter)
    CSV_file = result_checker(CSV_file, Temp_Matrixr)
    
    return CSV_file, Temp_Matrixr


def earliest_allowable_day(cycle_length: int) -> int:
    
    # No cycle info
    if not (isinstance(cycle_length, (int, np.integer)) or isinstance(cycle_length, (float, np.floating))):
        return 10
    
    # Short cycle
    if cycle_length < 25:
        return max(cycle_length - 14, 7)
    
    # Normal cycle
    elif 25 <= cycle_length:
        return 10


def checker(CSV_cycle, Temp_Matrixr):
    
    confidence_limit = 0.70 # It is actually 0.75 for the app
    
    if CSV_cycle['confidence'].iloc[0] >= confidence_limit:
        # Case 1: If the default Temp Matrix was used
        default_E = np.array([[0,0,0,0,1], [0,0,0,0,1], [0,0,0,0,1], [0,0,0,0,1], [0,0,0,0,1], [0,0,0,0,1], [0,0,0,0,1], [0,0,0,0,1], [0,0,0,0,1], [0,0,0,0,1]])
        if np.array_equal(Temp_Matrixr, default_E): # don't use
            CSV_cycle['confidence'] = 0.0
            return CSV_cycle
        
        ovulation_state = 5
        seq = list(CSV_cycle['uncovered_sequence'])
        if ovulation_state in seq:
            
            ovulation_index = seq.index(ovulation_state)
            
            # Case 2: If the ovulation is predicted during flow
            last_flow = CSV_cycle[CSV_cycle['period_flow'] == 4].index[-1] 
            if ovulation_index <= last_flow:
                CSV_cycle['confidence'] = 0.0
                return CSV_cycle
        
            # Case 3: If the ovulation is predicted too early
            cycle_length = max(CSV_cycle['average_cycle_length'].iloc[0], CSV_cycle['cycle_length'].iloc[0])
            min_day = earliest_allowable_day(cycle_length)
            min_day_index = min_day - 1
            if ovulation_index <  min_day_index : 
                CSV_cycle['confidence'] = 0.0
                return CSV_cycle
            
            # Case 4: If the ovulation is predicted too late
            max_day = cycle_length -  6
            max_day_index = max_day - 1
            if  max_day_index < ovulation_index:
                CSV_cycle['confidence'] = 0.0
                return CSV_cycle

    # No invalid conditions met, return unchanged variable
    return CSV_cycle


def result_checker(CSV_file, Temp_Matrixr):
    
    cycles = []
    for cycle in np.unique(CSV_file['cycle_number']) :
        CSV_cycle = CSV_file[CSV_file['cycle_number'] == cycle].reset_index(drop = True)
        cycles.append(checker(CSV_cycle, Temp_Matrixr))
        
    return pd.concat(cycles, axis = 0)
        

def get_ovulation_from_firebase(uid: str, 
                                sync_date: str,
                                input_cycle: int,
                                input_period: int,
                                period_dates: list,
                                soxai_temp_data: pd.DataFrame,
                                soxai_wakeup_data: pd.DataFrame):
    '''
    Calculates ovulation using the user firebase input (period_dates, cycle length, period length, etc)
    
    Args:
        uid (str): The user uid.
        sync_date (str): The date the user is syncing (for instance, today).
        input_cycle (int): The cycle length on the firebase.
        input_period (int): The input lenght on the firebase.
        period_dates (list[list[str]]): List of period str dates. The individual periods do not need to be ordered.
        soxai_temp_data (pd.DataFrame): SX_Detail_Prod, contains temperature data.
        soxai_wakeup_data (pd.DataFrame): SX_Daily_Prod, contains wakeup data.
    
    Returns:
        actual_results (dict): A dictionary of the results.
            Do not show the results if confidence < 0.75.
    '''
    
    # Get firebase data
    average_cycle = input_cycle
    sync_date = datetime.datetime.strptime(sync_date, "%Y-%m-%d").date()
    
    # Set default values
    normal_cycle_range = (21, 40)
    max_cycle_length = max(normal_cycle_range[-1], input_cycle + input_cycle/2)
    
    # Format period dates and order
    period_dates = [[datetime.datetime.strptime(date_str, "%Y-%m-%d").date() for date_str in p_date] for p_date in period_dates]
    indexed_period_dates = [(i, [adate for adate in group])
                            for i, group in enumerate(period_dates)]
    
    indexed_period_dates_sorted = sorted(indexed_period_dates, key=lambda x: x[1][0])
    period_dates = [group for _, group in indexed_period_dates_sorted]
    original_order_indices = [i for i, _ in indexed_period_dates_sorted]

    # Number the cycles
    cycle_nums = [i+ 1 for i in range(0, len(period_dates))]
    
    if len(cycle_nums) > 1 : # Multiple cycles
        # Cycle lengths
        cycle_lengths = [(period_dates[i+1][0] - period_dates[i][0]).days for i in range(len(period_dates)-1)]

        # Valid cycles
        valid_cycles = [1 if L <= max_cycle_length else 0 for L in cycle_lengths]
        
        # Current cycle
        average_cycle = int(np.nanmean([cycle_lengths[i] for i in range(len(valid_cycles)) if valid_cycles[i] > 0]))
        cycle_lengths.append(average_cycle)
        valid_cycles += [1 if (sync_date - period_dates[-1][0]).days <= max_cycle_length else 0 ]
        
    else: # Only one cycle
        cycle_lengths = [input_cycle]
        valid_cycles = [1 if (sync_date - period_dates[-1][0]).days <= max_cycle_length else 0 ]
    
    assert len(cycle_nums) == len(period_dates) == len(valid_cycles) == len(cycle_lengths), "Error!"
    
    # Evaluate
    results_indexed = []
    for i in range(len(cycle_nums)):
        
        current_period_dates = period_dates[i]
        cycle_num = cycle_nums[i]
        cycle_L = cycle_lengths[i]
        
        condition1 = valid_cycles[i] == 0 
        condition2 = sync_date <= current_period_dates[-1]
        if condition1 or condition2 : # Invalid            
            N = len(current_period_dates)
            flow = [1] * cycle_L
            flow[0:N] = [4] * N
            
            SX_Menstrual = {'_time': [str(current_period_dates[0] + i * datetime.timedelta(1)) for i in range(cycle_L)],
                          'average_cycle_length': [average_cycle] * cycle_L,
                          'confidence': [0] * cycle_L,
                          'cycle_length': [cycle_L] * cycle_L,
                          'cycle_number': [cycle_num] * cycle_L,
                          'period_flow': flow,
                          'period_length': [N] * cycle_L,
                          'temperature_observed': [1] * cycle_L,
                          'uncertainty': [2] * cycle_L,
                          'uncovered_sequence':[1] * cycle_L
                            }
            SX_Menstrual['_time'] = list(pd.to_datetime(SX_Menstrual['_time']).astype(str))
        
        else: # Valid
            L = len(current_period_dates)
                
            # Format data
            soxai_period_data = pd.DataFrame({"uid": [uid] * L,
                                 "date_of_menstruation": current_period_dates,
                                 "input_cycle_length": [cycle_L] * L,
                                 "cycle_number": [cycle_num] * L,
                                 "blood_flow_intensity": ['light'] * L, 
                                 "input_period_length": [L] * L
                                 })
            
            CSV_file, _ = ovulation_process(soxai_period_data, soxai_temp_data, soxai_wakeup_data)
            SX_Menstrual = CSV_file.to_dict(orient='list')
            SX_Menstrual['_time'] = SX_Menstrual.pop('calendar_dates')
            SX_Menstrual['_time'] = list(pd.to_datetime(SX_Menstrual['_time']).astype(str))

        results_indexed.append({
                    'original_index': original_order_indices[i],
                    'SX_Menstrual': SX_Menstrual
                    })
            
    # Sort results back to original order
    results_indexed = sorted(results_indexed, key=lambda x: x['original_index'])

    # Extract final results
    actual_results = [r['SX_Menstrual'] for r in results_indexed]
                      
    return actual_results