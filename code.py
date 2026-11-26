import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==================================================
# 1. LOAD DATASET
# ==================================================

print("PROGRAM STARTED!", flush=True)

file_path = Path(__file__).parent / "smart_city_traffic_mobility.csv"
df = pd.read_csv(file_path)

print("Dataset loaded successfully!", flush=True)
print("Dataset shape:", df.shape, flush=True)

df["timestamp"] = pd.to_datetime(df["timestamp"])
df["road_id"] = df["road_id"].astype(str)

df = df.sort_values("timestamp").reset_index(drop=True)


# ==================================================
# 2. EXTRACT TIME AND DAY
# ==================================================

df["hour"] = df["timestamp"].dt.hour
df["day_of_week"] = df["timestamp"].dt.dayofweek


# ==================================================
# 3. FEATURE ENGINEERING
# ==================================================

df["time_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
df["time_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

df["day_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
df["day_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)


# ==================================================
# 4. FEATURES AND TARGET
# ==================================================

features = [
    "time_sin",
    "time_cos",
    "day_sin",
    "day_cos",
    "road_id"
]

target = "vehicle_count"

X = df[features]
y = df[target]


# ==================================================
# 5. PREPROCESSING
# ==================================================

numeric_features = [
    "time_sin",
    "time_cos",
    "day_sin",
    "day_cos"
]

categorical_features = ["road_id"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("road", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)


# ==================================================
# 6. TRAIN / TEST SPLIT
# ==================================================

print("\nPreparing training and testing data...", flush=True)

cutoff = df["timestamp"].quantile(0.80)

train_mask = df["timestamp"] < cutoff
test_mask = df["timestamp"] >= cutoff

X_train = X.loc[train_mask]
y_train = y.loc[train_mask]

X_test = X.loc[test_mask]
y_test = y.loc[test_mask]

# Sample training data for faster KNN
X_train = X_train.sample(
    n=min(5000, len(X_train)),
    random_state=42
)

y_train = y_train.loc[X_train.index]

# Sample testing data
X_test = X_test.sample(
    n=min(1000, len(X_test)),
    random_state=42
)

y_test = y_test.loc[X_test.index]

print("Training records:", len(X_train), flush=True)
print("Testing records:", len(X_test), flush=True)


# ==================================================
# 7. BUILD AND TRAIN KNN MODEL
# ==================================================

print("\nBuilding KNN model...", flush=True)

model = Pipeline([
    ("preprocessor", preprocessor),

    ("knn", KNeighborsRegressor(
        n_neighbors=7,
        weights="distance",
        metric="euclidean",
        n_jobs=-1
    ))
])

print("Training model... please wait", flush=True)

model.fit(X_train, y_train)

print("Model training completed!", flush=True)


# ==================================================
# 8. MODEL EVALUATION
# ==================================================

print("\nEvaluating model...", flush=True)

y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))


print("\n" + "=" * 50)
print("          KNN MODEL PERFORMANCE")
print("=" * 50)

print(f"R² Score : {r2:.4f}")
print(f"MAE     : {mae:.2f} vehicles")
print(f"RMSE   : {rmse:.2f} vehicles")

print("=" * 50, flush=True)


# ==================================================
# 9. USER INPUT
# ==================================================

print("\n")
print("=" * 50)
print("        TRAFFIC PREDICTION SYSTEM")
print("=" * 50)


# ---------- TIME INPUT (12-HOUR FORMAT) ----------

while True:

    new_time = input(
        "Enter time (HH:MM, e.g. 08:30): "
    ).strip()

    try:

        time_parts = new_time.split(":")

        if len(time_parts) != 2:
            raise ValueError

        input_hour = int(time_parts[0])
        minute = int(time_parts[1])

        if 1 <= input_hour <= 12 and 0 <= minute <= 59:
            break

        else:
            print("Invalid time. Use hours 1-12 and minutes 00-59.")

    except ValueError:

        print("Invalid format. Please enter time like 08:30.")


# ---------- AM OR PM INPUT ----------

while True:

    am_pm = input("Enter AM or PM: ").strip().upper()

    if am_pm in ["AM", "PM"]:
        break

    else:
        print("Invalid input. Enter AM or PM.")


# Convert to 24-hour format for the model

if am_pm == "AM":

    if input_hour == 12:
        hour = 0
    else:
        hour = input_hour

else:  # PM

    if input_hour == 12:
        hour = 12
    else:
        hour = input_hour + 12


# ---------- DAY INPUT ----------

days = {
    "Monday": 0,
    "Tuesday": 1,
    "Wednesday": 2,
    "Thursday": 3,
    "Friday": 4,
    "Saturday": 5,
    "Sunday": 6
}

while True:

    new_day = input(
        "Enter day of week (Monday-Sunday): "
    ).strip().capitalize()

    if new_day in days:

        day_number = days[new_day]
        break

    else:

        print("Invalid day. Please enter Monday to Sunday.")


# ---------- ROAD INPUT ----------

available_roads = sorted(df["road_id"].unique())

print("\nAvailable roads:")
print(", ".join(available_roads))

while True:

    new_road = input("\nEnter road ID: ").strip()

    if new_road in available_roads:
        break

    else:
        print("Invalid road ID. Choose one from the list.")


# ==================================================
# 10. PREPARE USER INPUT
# ==================================================

time_decimal = hour + minute / 60

input_data = pd.DataFrame({

    "time_sin": [
        np.sin(2 * np.pi * time_decimal / 24)
    ],

    "time_cos": [
        np.cos(2 * np.pi * time_decimal / 24)
    ],

    "day_sin": [
        np.sin(2 * np.pi * day_number / 7)
    ],

    "day_cos": [
        np.cos(2 * np.pi * day_number / 7)
    ],

    "road_id": [new_road]
})


# ==================================================
# 11. MAKE PREDICTION
# ==================================================

prediction = model.predict(input_data)[0]


# ==================================================
# 12. DISPLAY PREDICTION
# ==================================================

print("\n")
print("=" * 50)
print("            PREDICTION RESULT")
print("=" * 50)

print(f"Time                   : {input_hour:02d}:{minute:02d} {am_pm}")
print(f"Day                    : {new_day}")
print(f"Road ID                : {new_road}")
print(f"Predicted vehicle count : {prediction:.2f}")

print("=" * 50, flush=True)


# ==================================================
# 13. GRAPH 1: ACTUAL VS PREDICTED
# ==================================================

plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred, alpha=0.4)

min_value = min(y_test.min(), y_pred.min())
max_value = max(y_test.max(), y_pred.max())

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    "r--",
    label="Perfect Prediction"
)

plt.xlabel("Actual Vehicle Count")
plt.ylabel("Predicted Vehicle Count")

plt.title(f"Actual vs Predicted Vehicle Count (R² = {r2:.3f})")

plt.legend()
plt.grid(True)
plt.tight_layout()


# ==================================================
# 14. GRAPH 2: AVERAGE TRAFFIC BY HOUR
# ==================================================

hourly_traffic = df.groupby("hour")["vehicle_count"].mean()

plt.figure(figsize=(10, 5))

plt.plot(
    hourly_traffic.index,
    hourly_traffic.values,
    marker="o"
)

plt.xlabel("Hour of Day")
plt.ylabel("Average Vehicle Count")

plt.title("Average Traffic by Hour")

plt.xticks(range(0, 24))
plt.grid(True)
plt.tight_layout()


# ==================================================
# 15. DISPLAY GRAPHS
# ==================================================

print("\nDisplaying graphs...", flush=True)

plt.show()

print("\nPROGRAM FINISHED!", flush=True)