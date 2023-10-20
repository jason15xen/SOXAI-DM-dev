#Read first
#---------------------------------------------------------------------------
    #Version for Soxai ring only 
    #Generates CSV file
    #Modify lines after 966

#---------------------------------------------------------------------------
#Modules import
#---------------------------------------------------------------------------
import datetime 
import numpy as np
import pandas as pd
from scipy import stats
import math
import statistics


#---------------------------------------------------------------------------
#Git commands
#---------------------------------------------------------------------------
# !git add "Working_version_hmm.py"
# !git commit -m "initial commit"
# !git push

#---------------------------------------------------------------------------
#Main Functions
#---------------------------------------------------------------------------

def initialize_output(soxai_temp_data,soxai_period_data):
    '''Initializing the first output csv file for the user.
        Excludes the current cycle (which will be incomplete).'''
    # print(locals())
        
    if 'CSV_file' not in locals() : #if the output csv is not generated (first time prediction)
        
        #Initial values:
        input_cycle_length = soxai_period_data['Input cycle length'][0]
        input_period_length = soxai_period_data['Input period length'][0]
        d = {'Cycle Number': [0], 'Calendar Dates': [0], 'Period flow':['6end'], "Cycle length":[input_cycle_length],"Period length": [input_period_length], "Average cycle length":[input_cycle_length], "Uncovered sequence":['PERIOD']}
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
        elif i.lower() =="high": hmm_terms.append("2High")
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

def wearing_data_func(soxai_temp_data):
    '''Only keeps the data when the user wears the ring
        Valid data only if sleep_sleep > -1 and sleep_sleep != None.'''
        
    wearing_data = soxai_temp_data.copy()    
    indx = []
    for i in range(len(wearing_data)):
        if not (wearing_data['sleep_sleep'].iloc[i] > -1 and wearing_data['sleep_sleep'].iloc[i] != None) :
            indx.append(i)
    indx.reverse()
    wearing_data = wearing_data.drop(indx).reset_index()
    
    wearing_data = utc_offset_mins(wearing_data)

    return wearing_data


def utc_offset_mins(wearing_data):
    '''Accounts for the local time. 
        Changes dates and time to local time'''
    from datetime import datetime, timedelta
    wearing_data['_time'] = pd.to_datetime( wearing_data['_time'], format='%Y-%m-%d %H:%M:%S%z')
    
    time = wearing_data['_time'].tolist(); 
    mins = wearing_data['utc_offset_mins'].tolist()
    mins = [timedelta(hours = x / 60) for x in mins]
    for i in range(len(time)):
        time[i] = time[i] +mins[i]  
    
    wearing_data = wearing_data.drop(['_time','utc_offset_mins','sleep_sleep'],axis = 1)
    wearing_data.insert(1,'_time',time,True)
    wearing_data = wearing_data.drop(['index'],axis=1)
    return wearing_data

   

def wakeup_temp(soxai_temp_data):
    '''The name is slightly misleading, 
        but it's the temperature during each night (sleep). '''
   
    from datetime import datetime, timedelta
    wakeup_temps = wearing_data_func(soxai_temp_data)
    wakeup_temps = wakeup_temps.dropna(how='all') #formatting
    wakeup_temps = wakeup_temps.rename(columns={'_time':'time'}) #formatting

    temp_state = wakeup_temps['temperature'].tolist(); time_state = wakeup_temps['time'].tolist()
    
    my_time = {}; my_temps = {}; my_sleep = {}
    ii = 1; my_time["Day" + str(ii)] = []; my_temps["Day" + str(ii)] = []; my_sleep["Day" + str(ii)] = []
    
    #Divide sleeps into nights of sleep
    for i in range(1,len(temp_state)):
        if (time_state[i]-time_state[i - 1]).seconds/60 > 60:
            ii += 1; my_time["Day"+str(ii)] = []; my_temps["Day" + str(ii)] = [];my_sleep["Day" + str(ii)] = []
        
        my_time["Day" + str(ii)].append(time_state[i]);
        my_temps["Day" + str(ii)].append(temp_state[i]); 


    #remove "naps", sleeps shorter than 4 hours
    leng = len(my_time)                                                       
    for i in range(leng):
        if len(my_time["Day" + str(i + 1)])*5 < 60*4: 
            my_time.pop("Day"+str(i + 1), None);
            my_temps.pop("Day"+str(i + 1), None);
    

    
    m = list(my_time.values()); len_m = len(m); i = 0
    n=list(my_temps.values())
    while i<len_m - 1:
        if str(m[i][0])[:-9] == str(m[i + 1][0])[:-9]:
            m[i] += m[i + 1]; del m[i + 1]; del n[i + 1]; len_m = len(m); 
        i += 1
            
            
    mylist = []; mylist2 = [] 
    for i in m:
        mylist2.append(str(i[0])[:-9])
        mylist.append(i[0])
    
    #Clean up list (remove na)
    newlist = []
    for l in n:
        newlist.append( [x for x in l if not np.isnan(x)])
        
        
    x = []; r = []; 
    for i in range(len(newlist)):
        x.append(list(abs(stats.zscore(newlist[i]))))
    for i in range(len(x)):
            s = [];
            for ii in range(len(x[i])):
                if x[i][ii] < 1.5: #outlier removal (can edit this line)
                    s += [n[i][ii]]
            #choose either mean, max, median:        
            #s = statistics.mean(s)   #mean temperatures 
            #s = max(s)                #max temperatures
            s = statistics.median(s) #median temperatures
            r.append(s)
 
    
    
    #Change time stamp to dates
    #to avoid having the same date 2x, remove time and change to sleep day order
    mylist2 = [datetime.strptime(str(mylist[i])[0:10],'%Y-%m-%d') for i in range(len(mylist))]
    
    for i in range(len(mylist) - 1):
        if mylist[i].hour < 12: #for people who go to bed in the early morning
            mylist2[i] = mylist2[i] - timedelta(1)
    
    d = {"date":mylist2, 'Temperature Deviation (°C)':r}
    df = pd.DataFrame(data=d)
    df['date'] = pd.to_datetime(df['date'], format='%Y/%m/%d %H:%M:%S')
    
    
    return df


def max_temp_fun(soxai_original_data):
    '''Maximum temperature of the day'''
    str_len = 15
    lowest_t = soxai_original_data.copy()
    lowest_t = lowest_t.dropna(how='all')
    lowest_t = lowest_t.rename(columns={'_time':'time'})
    lowest_t['time'] = (lowest_t['time'].astype(str).str[:-str_len])
    lowest_t['time'] = pd.to_datetime(lowest_t['time'], format='%Y-%m-%d')
    lowest_t = lowest_t.groupby(['time']).max().reset_index()
    lowest_t = lowest_t.rename(columns={'temperature':'Temperature Deviation (°C)'})
    lowest_t = lowest_t.rename(columns={'time':'date'})
    return lowest_t


def my_data(Temperature_seq):
    '''Removes 1NA from list (when there is no user input), but preserves indices for list calculations.'''
    import math
    a = [];ind = [];
    for x in range(len(Temperature_seq)):
        if isinstance(Temperature_seq[x], float) and not math.isnan(Temperature_seq[x]):
            a.append(Temperature_seq[x])
        elif isinstance(Temperature_seq[x], str) and Temperature_seq[x] != "1NA":
            a.append(Temperature_seq[x])
        else: ind.append(x)

    return a,ind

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
    # print("temp", Temp)
    # Temp = Temp[:3]
    # print("temp", Temp)
   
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
        # print(temperature_probabilities)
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

    
def dataframe_complete_cycles(new_cycles,soxai_period_data,soxai_temp_data,Temp_Matrixr):
    '''Create a new dataframe (matrix) for completed cycles.
        These cycles have fixed data because the cycle is completed, and no new temperature data is added.'''
    
    #Convert str dates to datetime
    soxai_period_data['Date of menstruation'] = pd.to_datetime(soxai_period_data['Date of menstruation'])
        
    #Convert str Blood flow intensity to HMM terms
    hmm_terms = convert_to_hmm(soxai_period_data['Blood flow intensity'].tolist())
        
    #Initial values:
    cycle_numbers = soxai_period_data['Cycle number'].tolist()
    
    #For CSV file
    cal_column = [];  cyc_len_col = []; period_len_col = []; period_flow = [];
    cycle_num = []; temp_sequence = []; temp_obs = []; uncertain = []; confidence = []
   
    for i in new_cycles[0:-1]:  #for every past completed cycle - exclude most recent
        Period_days = cycle_numbers.count(i)
        ind2 = cycle_numbers.index(i)
        ind1 = cycle_numbers.index(i + 1)
        cyc_l = (soxai_period_data['Date of menstruation'][ind1]-soxai_period_data['Date of menstruation'][ind2]).days
        
        Period_flow = ['1NA'] * int(cyc_l)
        Period_flow[0:Period_days] = hmm_terms[ind2:ind1]
        Period_flow[-1] = '6end'
        
        Cycle_length = cyc_l
        Period_length = Period_days

        Calendar_dates = [soxai_period_data['Date of menstruation'][ind2]]
        for ii in range(cyc_l - 1): 
            Calendar_dates.append(Calendar_dates[-1] + datetime.timedelta(1))
        
        #Two temps are generated (in case one cannot make a prediction)
        #I think there should be a step to cut the soxai_temp_data to avoid repetition... 
        sleep_temp = wakeup_temp(soxai_temp_data)
        print(sleep_temp)
        lowest_temp = max_temp_fun(soxai_temp_data)
        
        #Obtained predictions for completed cycles
        x, Unc_temp_seq, Temperature_obs, Temp_Matrixr, uncertainty, w_d = complete_cycle_predictions(sleep_temp,Calendar_dates,Period_flow,Period_length,Temp_Matrixr)
        
        if x == 0: #if no prediction can be made due to data not being good
           x, Unc_temp_seq, Temperature_obs, Temp_Matrixr, uncertainty, w_d = complete_cycle_predictions(lowest_temp,Calendar_dates,Period_flow,Period_length,Temp_Matrixr)
        
        # print(Unc_temp_seq)
        # print(Temperature_obs)
        # print(w_d)
        confident = confidence_score(Unc_temp_seq, Temperature_obs,w_d)
        
        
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
        
    d = {'Cycle Number': cycle_num, 'Calendar Dates': cal_column, 'Period flow':period_flow, "Cycle length":cyc_len_col,"Period length": period_len_col,"Temperature observed":temp_obs,"Uncovered sequence":temp_sequence,"Confidence":confidence, "Uncertainty":uncertain}
    df = pd.DataFrame(data=d)
    return df
 
    
def dataframe_partial_cycles(new_cycles,soxai_period_data_copy,soxai_temp_data,CSV_file,Temp_Matrixr):
    '''Create new dataframes for partial cycles (the current cycle is not complete).
        The current cycle is incomplete cycles and predictions must be updated as new days of temperature data are added.'''
    
    #Convert str dates to datetime
    soxai_period_data_copy['Date of menstruation'] = pd.to_datetime(soxai_period_data_copy['Date of menstruation'])
        
    #Convert str Blood flow intensity to HMM terms
    hmm_terms = convert_to_hmm(soxai_period_data_copy['Blood flow intensity'].tolist())
    
    #Initial values:
    cycle_numbers = soxai_period_data['Cycle number'].tolist()
    i = new_cycles[0]
    Period_length = cycle_numbers.count(i)
    ind2 = 0

    if CSV_file['Calendar Dates'].iloc[-1]<=soxai_period_data_copy['Date of menstruation'].iloc[0]+datetime.timedelta(int(CSV_file['Average cycle length'].iloc[-1])):
        cyc_l = int(CSV_file['Average cycle length'].iloc[-1])
    else:
        cyc_l = int((CSV_file['Calendar Dates'].iloc[-1]-soxai_period_data_copy['Date of menstruation'].iloc[0]).days+1)
    

    # print(cyc_l)
    Period_flow = ['1NA'] * int(cyc_l)
    Period_flow[0:Period_length] = hmm_terms
    Cycle_length = [cyc_l] * cyc_l
    period_length = [Period_length] * cyc_l
    
    Calendar_dates = [soxai_period_data_copy['Date of menstruation'][ind2]]
    for ii in range(cyc_l - 1): 
        Calendar_dates.append(Calendar_dates[-1]+datetime.timedelta(1))
    
    #Two temps are generated (in case one cannot make a prediction)
    sleep_temp = wakeup_temp(soxai_temp_data) 
    lowest_temp = max_temp_fun(soxai_temp_data)
    print(sleep_temp)
    
    #Obtained predictions for completed cycles
    x, Unc_temp_seq, Temperature_obs, Temp_Matrixr, uncertainty, w_d = complete_cycle_predictions(sleep_temp, Calendar_dates,Period_flow,Period_length,Temp_Matrixr)
    if x ==0: #if no prediction can be made due to data not being good
        x, Unc_temp_seq, Temperature_obs, Temp_Matrixr, uncertainty, w_d = complete_cycle_predictions(lowest_temp, Calendar_dates,Period_flow,Period_length,Temp_Matrixr) 
    
    print(Unc_temp_seq)
    print(Temperature_obs)
    print(w_d)
    confidence = confidence_score(Unc_temp_seq, Temperature_obs,w_d)
    confidence = [confidence] * cyc_l
    uncertain = [uncertainty] * cyc_l
    
    df = output_csv(Calendar_dates,Cycle_length,period_length,Period_flow,i,Unc_temp_seq,Temperature_obs,uncertain,confidence)

    
    return df, Temp_Matrixr


def complete_cycle_predictions(sleep_temp, Calendar_dates,Period_flow,Period_length,Temp_Matrixr):
    '''Ovulation predictions for past cycles, that are completed. 
        Useful for the beta testing, when we receive many past cycles' data at once.'''
        
    temp_list = sleep_temp['Temperature Deviation (°C)'].tolist()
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
    # print(overlap)
    
    for ii in overlap:    
        Temperature_seq[Calendar_dates.index(ii)] = temp_list[0]
        temp_list.pop(0)
    iii = 0
    # print(Temperature_seq)
    # print(Period_length)
    
    Temp_Matrix, T_low, T_high, w_d = temperature_probabilities(Temperature_seq,Period_length)
    # print(Temp_Matrix)
    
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
        uncertainty = 2
    
    if '5Ovu' in  Unc_temp_seq: x = 1
    else: x = 0
    return x, Unc_temp_seq, Temperature_obs, Temp_Matrixr, uncertainty, w_d



def parameter_reset(CSV_file, soxai_period_data):
    '''Defaults to the last cycle (incomplete) in the csv of predictions. 
        So past predictions of complete cycles do not have to be computed again.'''
    last_cyc_logged = CSV_file["Cycle Number"].iloc[-1]
    last_period_flow = CSV_file["Period flow"].iloc[-1]
    
    cycle_numbers_set = list(set(soxai_period_data['Cycle number']))
    new_cycles = []; new_cycles += [i for i in cycle_numbers_set if (i == last_cyc_logged and last_period_flow != '6end') or i > last_cyc_logged]
    # print(new_cycles)
    return new_cycles

def new_cycle_predictions(CSV_file,soxai_temp_data, soxai_period_data,Temp_Matrixr):
    '''Daily predictions for new cycles after initial inputs from user'''
    
    new_cycles = parameter_reset(CSV_file, soxai_period_data)
    soxai_period_data_copy = soxai_period_data.copy()
    
    #Two cases: newcycles=[1 item] and newcycles=[2 items]
    
    #Part 1: Past cycles
    if len(new_cycles) > 1: #assumes newcycles!=[], and for past cycles
            
        #delete useless data (data already predicted)
        idx = soxai_period_data['Cycle number'].tolist().index(new_cycles[0])
        soxai_period_data = soxai_period_data.drop(labels = range(0, idx), axis = 0).reset_index()
        soxai_period_data = soxai_period_data.drop(labels = 'index', axis = 1)
        # print(new_cycles)

        #Get predictions for completed cycles
        df,Temp_Matrixr = dataframe_complete_cycles(new_cycles,soxai_period_data,soxai_temp_data,Temp_Matrixr)
        
        #Calculate average cycle length (useful info)
        avg_cyc = int(len(df)/df['Cycle Number'].iloc[-1])
        df["Average cycle length"] = [avg_cyc] * len(df)
        
        #Delete past predictions for incomplete cycles if they exist, and re-update using new data
        cyc_num_list = CSV_file['Cycle Number'].tolist()[::-1]
        i = 0
        while cyc_num_list[i] == new_cycles[0]: #search from the top (faster)
            i += 1
        CSV_file = CSV_file.drop(labels=range(len(CSV_file)-i, idx), axis=0) #delete previous predictions
        
        #Update new predictions
        CSV_file = pd.concat([CSV_file,df]).reset_index().drop(labels='index', axis=1)
       
        if CSV_file['Cycle Number'].iloc[0] == 0: CSV_file=CSV_file.drop(labels=0, axis=0) #delete previous predictions
        CSV_file = CSV_file.reset_index()  
        CSV_file = CSV_file.drop(labels='index', axis=1)
        # print(new_cycles)
    
    
    #Part 2: Current cycle  
    new_cycles = parameter_reset(CSV_file, soxai_period_data)
    # print(new_cycles)
    if new_cycles != []:  #assumes newcycles!=[], and for current cycle
        avg_cyc = CSV_file['Average cycle length'].iloc[-1]
        
        #delete useless data (data already predicted)
        idx = soxai_period_data_copy['Cycle number'].tolist().index(new_cycles[-1])
        soxai_period_data_copy = soxai_period_data_copy.drop(labels=range(0, idx), axis=0).reset_index()
        soxai_period_data_copy = soxai_period_data_copy.drop(labels='index', axis=1)
            
        #Generate new prediction
        df2,Temp_Matrixr = dataframe_partial_cycles(new_cycles,soxai_period_data_copy,soxai_temp_data,CSV_file,Temp_Matrixr)
        df2["Average cycle length"] = [avg_cyc] * len(df2)
        
        #Delete past predictions if they exist for current incomplete cycle
        i = 0
        while CSV_file['Cycle Number'].tolist()[::-1][i] == new_cycles[-1]: #search from the top (faster)
            i += 1
        CSV_file = CSV_file.drop(labels=range(len(CSV_file)-i, idx), axis=0) #delete previous predictions
        
        #Update new predictions
        CSV_file = pd.concat([CSV_file,df2]).reset_index()  
        CSV_file = CSV_file.drop(labels='index', axis=1)

    return CSV_file,Temp_Matrixr.values
    


#---------------------------------------------------------------------------
#Main Classes
#---------------------------------------------------------------------------
class ProbabilityVector:
    
    def __init__(self, probabilities: dict):
        states = probabilities.keys() #We will have 10 states 
        probs  = probabilities.values()
        assert len(states) == len(probs), "The probabilities must match the states."
        assert len(states) == len(set(states)), "The states must be unique."
        assert abs(sum(probs) - 1.0) < 1e-12, "The probabilities must sum up to 1."
        assert len(list(filter(lambda x: 0 <= x <= 1, probs))) == len(probs), "The probabilities must be numbers in the interval of [0, 1]."
        
        self.states = sorted(probabilities)
        self.values = np.array(list(map(lambda x: 
            probabilities[x], self.states))).reshape(1, -1)
        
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



#---------------------------------------------------------------------------
#Run the bottom code:     
#---------------------------------------------------------------------------
    #Two CSV files are loaded
    #(1) Regular csv file with temperatures
    #(2) Menstruation flow csv file with dates, flow intensity, and cycle number


#-------------------------
#Sabrina Crepaldi data
#-------------------------
soxai_period_data = pd.DataFrame(pd.read_csv('Flow_dates_SC_v3.csv'))
soxai_temp_data = pd.DataFrame(pd.read_csv('sabrina_crepaldi_temp.csv'), columns=['_time','health_T','sleep_sleep','utc_offset_mins'])

#-------------------------
#Kanako I. data
#-------------------------
# soxai_period_data = pd.DataFrame(pd.read_csv(r'C:\Users\15149\Desktop\Internships\Testing data\Kanako Izawa\Flow_dates_KI_beta_test.csv'))
# soxai_temp_data = pd.DataFrame(pd.read_csv(r'C:\Users\15149\Desktop\Internships\Testing data\Kanako Izawa\soxai_app_17-2.csv'), columns=['_time','health_T','sleep_sleep','utc_offset_mins'])

#-------------------------
#Watanabe-san data
#-------------------------
# soxai_period_data = pd.DataFrame(pd.read_csv(r'C:\Users\15149\Desktop\Internships\Testing data\Watanabe\Flow_dates_watanabe.csv'))
# soxai_temp_data = pd.DataFrame(pd.read_csv(r'C:\Users\15149\Desktop\Internships\Testing data\Watanabe\_tmp_soxai_app_238_20230619151725.csv'), columns=['_time','health_T','sleep_sleep','utc_offset_mins'])

#-------------------------
# Yuka H. Data
#soxai_period_data = pd.DataFrame(pd.read_csv(r'C:\Users\15149\Desktop\Internships\Testing data\Yuka Hasebe\Flow_dates_YH_beta_test.csv'))
#soxai_temp_data = pd.DataFrame(pd.read_csv(r'C:\Users\15149\Desktop\Internships\Testing data\Yuka Hasebe\Yuka_data2.csv'), columns=['_time','health_T','sleep_sleep','utc_offset_mins'])
#-------------------------

#-------------------------
# #Qinru Z. data
#-------------------------
# soxai_period_data = pd.DataFrame(pd.read_csv(r'C:\Users\15149\Desktop\Internships\Testing data\Qinru Zheng\Flow_dates_QZ_beta_test.csv'))
# soxai_temp_data = pd.DataFrame(pd.read_csv(r'C:\Users\15149\Desktop\Internships\Testing data\Qinru Zheng\QZ-data.csv'), columns=['_time','health_T','sleep_sleep','utc_offset_mins'])

#-------------------------
#Yang L. data
#-------------------------
# soxai_period_data = pd.DataFrame(pd.read_csv(r'C:\Users\15149\Desktop\Internships\Testing data\Yang Li\Flow_dates_YL_beta_test.csv'))
# soxai_temp_data = pd.DataFrame(pd.read_csv(r'C:\Users\15149\Desktop\Internships\Testing data\Yang Li\LI_YANG_Cycle1.csv'), columns=['_time','health_T','sleep_sleep','utc_offset_mins'])

#-------------------------
#Xia Y. data
#-------------------------
# soxai_period_data = pd.DataFrame(pd.read_csv(r'C:\Users\15149\Desktop\Internships\Testing data\Xia Yang\Flow_dates_XY_beta_test.csv'))
# soxai_temp_data = pd.DataFrame(pd.read_csv(r'C:\Users\15149\Desktop\Internships\Testing data\Xia Yang\YANG_XIA_Cycle1.csv'), columns=['_time','health_T','sleep_sleep','utc_offset_mins'])


#Due to a change in the parameter name in the temperature CSV file
soxai_temp_data = soxai_temp_data.rename(columns={'health_T':'temperature'})

#Predictions
CSV_file,Temp_Matrixr = initialize_output(soxai_temp_data,soxai_period_data) #will run once initially if there is no CSV file
if 'CSV_file' in locals(): #runs every day
    CSV_file,Temp_Matrixr = new_cycle_predictions(CSV_file, soxai_temp_data, soxai_period_data, array_to_ProbabilityMatrix(Temp_Matrixr))
    
  
#Save prediction data
# path = r'C:\Users\15149\Desktop\Internships\Testing data\name'
# CSV_file.to_csv("name_predictions.csv")
print(CSV_file['Uncovered sequence'])

# 過去サイクルすべてぶちこむ
def create_input_df(past_cycles_detail, median_temerature_list):
    return
