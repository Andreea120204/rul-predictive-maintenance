# Configuratie centrala — cai, hiperparametri, constante.
import os

# Dataset mode
# DATASET=cmapss  =>  pipeline-ul foloseste date NASA C-MAPSS
# DATASET=default =>  pipeline-ul foloseste eviot.csv (EVIoT-PredictiveMaint)
DATASET = os.environ.get("DATASET", "default")

# Cai
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW = os.path.join(PROJECT_ROOT, "data", "raw")

if DATASET == "cmapss":
    DATA_PROCESSED = os.path.join(PROJECT_ROOT, "data", "processed_cmapss")
    MODELS_DIR = os.path.join(PROJECT_ROOT, "models_cmapss")
    REPORTS_FIGURES = os.path.join(PROJECT_ROOT, "reports", "figures_cmapss")
    REPORTS_METRICS = os.path.join(PROJECT_ROOT, "reports", "metrics_cmapss")
else:
    DATA_PROCESSED = os.path.join(PROJECT_ROOT, "data", "processed_eviot")
    MODELS_DIR = os.path.join(PROJECT_ROOT, "models_eviot")
    REPORTS_FIGURES = os.path.join(PROJECT_ROOT, "reports", "figures_eviot")
    REPORTS_METRICS = os.path.join(PROJECT_ROOT, "reports", "metrics_eviot")

# Dataset
TARGET_COL = "RUL"
FAILURE_COL = "Failure_Probability"
MAX_RUL_CAP = 150

# Feature groups
BRAKE_FEATURES = [
    "Brake_Pad_Wear",
    "Brake_Pressure",
    "Reg_Brake_Efficiency",
]

TIRE_SUSPENSION_FEATURES = [
    "Tire_Pressure",
    "Tire_Temperature",
    "Suspension_Load",
]

ENVIRONMENT_FEATURES = [
    "Ambient_Temperature",
    "Ambient_Humidity",
    "Route_Roughness",
    "Load_Weight",
]

MOTOR_FEATURES = [
    "Motor_Temperature",
    "Motor_Vibration",
    "Motor_Torque",
    "Motor_RPM",
    "Driving_Speed",
]

CYCLE_FEATURES = [
    "cycle_position",
    "time_since_failure",
    "cycle_length_norm",
]

BASE_FEATURES = (
    BRAKE_FEATURES
    + TIRE_SUSPENSION_FEATURES
    + ENVIRONMENT_FEATURES
    + MOTOR_FEATURES
    + CYCLE_FEATURES
)

EV_SPECIFIC = ["soc", "soh", "battery", "charge", "cycles",
               "voltage", "current", "power_consumption"]
LABEL_LIKE = ["rul", "ttf", "failure", "maintenance", "health",
              "probability", "component"]
CUMULATIVE_EXCLUDE = ["distance_traveled", "idle_time"]

# Feature engineering
ROLLING_WINDOWS = [10, 30]
ROLLING_FEATURES = ["Brake_Pad_Wear", "Brake_Pressure", "Tire_Temperature"]
DIFF_FEATURES = ["Brake_Pad_Wear", "Brake_Pressure"]
INTERACTION_FEATURES = [
    ("Brake_Pressure", "Driving_Speed"),
    ("Brake_Pad_Wear", "Tire_Temperature"),
]

# Preprocessing
SEQ_LEN = 64
HORIZON = 1
STRIDE = 5
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Training
SEED = 42
BATCH_SIZE = 256
EPOCHS = 80
PATIENCE = 10
LEARNING_RATE = 1e-3

# LSTM
LSTM_UNITS_1 = 128
LSTM_UNITS_2 = 64
LSTM_DROPOUT = 0.2

# Transformer
TF_NUM_HEADS = 4
TF_KEY_DIM = 32
TF_FF_DIM = 128
TF_DROPOUT = 0.15
TF_NUM_BLOCKS = 2

# Praguri semafor
THRESHOLD_PERCENTILES = (33, 66)

# C-MAPSS (NASA Turbofan Engine Degradation)
CMAPSS_DIR = os.path.join(DATA_RAW, "cmapss")
CMAPSS_SUBSET = os.environ.get("CMAPSS_SUBSET", "FD001")
CMAPSS_MAX_RUL_CAP = 125          # Standard in literatura C-MAPSS
CMAPSS_SEQ_LEN = 30               # Lungime secventa (motoarele au ~130-360 cicluri)
CMAPSS_STRIDE = 1                 # Stride mic — dataset mai mic decat eviot.csv

# Coloane C-MAPSS
CMAPSS_COLUMNS = (
    ["unit_id", "cycle", "op1", "op2", "op3"]
    + [f"s{i}" for i in range(1, 22)]
)

# Senzori cu varianta ~0 in FD001/FD003 (o singura conditie operationala)
CMAPSS_CONST_SENSORS = {"s1", "s5", "s6", "s10", "s16", "s18", "s19"}

# Senzori cheie pentru feature engineering (cei care arata degradare)
CMAPSS_ROLLING_SENSORS = ["s2", "s3", "s4", "s7", "s11", "s12", "s15", "s20", "s21"]
CMAPSS_DIFF_SENSORS = ["s2", "s3", "s4", "s7", "s11", "s12", "s15", "s20", "s21"]
CMAPSS_ROLLING_WINDOWS = [5, 10]

# Proportie train/val din datele de antrenament (test-ul vine separat)
CMAPSS_TRAIN_RATIO = 0.80
