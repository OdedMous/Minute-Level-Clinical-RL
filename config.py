import torch


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ACTION_DIM = 36
STATE_VARS = ['Sex', 'AgeOnAdmission', 'WeightOnAdmission', 'Temperature', 'RespRate', 'SPO2',
                     'HeartFrequency', 'BloodPressureArterialSystolic', 'BloodPressureArterialDiastolic', 'BloodPressureArterialMAP', 'Kalium (BGA)',
                     'Natrium (ZL)', 'Chlorid (BGA)', 'Glukose (BGA)', 'Kreatinin (ZL)', 'Calcium (i) (BGA)',
                     'Bilirubin (gesamt) (ZL)', 'Leukocyten (ZL)', 'Thrombocyten (ZL)', 'PH (BGA)', 'PO2 (BGA)',
                     'PCO2 (BGA)', 'BE (B) (BGA)', 'HCO3 act (BGA)', 'Lactat (BGA)', 'FIO2', 'PaO2/FiO2', 'Urine (c)', 'shock_index']


OUTCOME_VAR = "HospitalDischargeType" # "HospitalDischargeType" # "DischargeState"
