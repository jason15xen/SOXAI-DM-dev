from SOXAI_SDK import temperature_probabilities, wakeup_temp, ovulation_process, initialize_output
import pytest
import pandas as pd

all_same_temperature = [
    '1NA', '1NA', 36.1875, 36.1875, '1NA', '1NA', '1NA', 36.1875, '1NA', '1NA', 36.1875, '1NA'
]

# this error happens when one cycle's temperature are all same except 1NA.
def test_temperature_probabilities():
    with pytest.raises(AssertionError):
        temperature_probabilities(all_same_temperature, 5)

# this error happens when input menstrual period overlap.
def test_menstrual_period_overlap():
    with pytest.raises(ValueError):
        soxai_period_data = pd.DataFrame(pd.read_csv('tests/csv/test_menstrual_period_overlap.csv'))
        soxai_temp_data = pd.DataFrame(pd.read_csv('demo_data/sabrina_crepaldi_temp.csv'), columns=['_time','health_T','sleep_sleep','utc_offset_mins'])
        soxai_temp_data = soxai_temp_data.rename(columns={'health_T':'temperature'})
        sleep_temp_max, sleep_temp_median = wakeup_temp(soxai_temp_data)
        # predictions
        CSV_file,Temp_Matrixr = initialize_output(soxai_period_data)
        CSV_file,Temp_Matrixr = ovulation_process(CSV_file, soxai_period_data, sleep_temp_max, sleep_temp_median,  True)
