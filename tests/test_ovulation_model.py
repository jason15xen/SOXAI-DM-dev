from SOXAI_SDK import temperature_probabilities, wakeup_temp, ovulation_process, TempValueError
import pytest
import pandas as pd

all_same_temperature = [
    '1NA', '1NA', 36.1875, 36.1875, '1NA', '1NA', '1NA', 36.1875, '1NA', '1NA', 36.1875, '1NA'
]

# this error happens when one cycle's temperature are all same except 1NA.
def test_temperature_probabilities():
    with pytest.raises(TempValueError):
        temperature_probabilities(all_same_temperature, 5)

# this error happens when input menstrual period overlap.
def test_menstrual_period_overlap():
    with pytest.raises(ValueError):
        soxai_period_data = pd.DataFrame(pd.read_csv('demo_data/sabrina - flow - 5 cycles.csv'))
        soxai_temp_data = pd.DataFrame(pd.read_csv('demo_data/sabrina - dailydetail - 5 cycles.csv'), columns=['_time','health_T','sleep_sleep','utc_offset_mins'])
        soxai_temp_data = soxai_temp_data.rename(columns={'health_T':'temperature'})
        soxai_wakeup_data = pd.DataFrame(pd.read_csv('demo_data/sabrina - dailyprod - 5 cycles.csv'))
        # predictions
        CSV_file,Temp_Matrixr = ovulation_process(soxai_period_data, soxai_temp_data, soxai_wakeup_data)
