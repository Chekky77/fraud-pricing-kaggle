"""
Fraud Detection in Taxi Pricing — Kaggle Competition
Обучение модели LightGBM с OOF-кросс-валидацией
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import matthews_corrcoef
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

# ==================== 1. Загрузка данных ====================
print("Loading data...")
train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')
test = test.rename(columns={'target': 'price'})

print(f"Train: {train.shape}, Test: {test.shape}")
print(f"Fraud %: {train['fraud'].mean()*100:.4f}%")

# ==================== 2. Feature Engineering ====================
def create_features(df):
    df = df.copy()

    # Временные признаки
    df['pickup_datetime'] = pd.to_datetime(df['pickup_datetime'])
    df['hour'] = df['pickup_datetime'].dt.hour
    df['day_of_week'] = df['pickup_datetime'].dt.dayofweek
    df['day'] = df['pickup_datetime'].dt.day
    df['month'] = df['pickup_datetime'].dt.month
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    df['is_night'] = ((df['hour'] >= 22) | (df['hour'] <= 5)).astype(int)
    df['is_rush_hour'] = ((df['hour'] >= 7) & (df['hour'] <= 10)) | ((df['hour'] >= 17) & (df['hour'] <= 20))
    df['is_rush_hour'] = df['is_rush_hour'].astype(int)

    # Расстояние
    df['distance'] = np.sqrt((df['pickup_longitude'] - df['dropoff_longitude'])**2 + 
                             (df['pickup_latitude'] - df['dropoff_latitude'])**2)

    # Признаки цены
    df['price_per_km'] = df['price'] / (df['distance'] + 0.001)
    df['price_per_passenger'] = df['price'] / (df['passenger_count'] + 0.001)
    df['price_log'] = np.log1p(df['price'].clip(lower=0))

    # Разница координат
    df['lon_diff'] = df['pickup_longitude'] - df['dropoff_longitude']
    df['lat_diff'] = df['pickup_latitude'] - df['dropoff_latitude']
    df['abs_lon_diff'] = np.abs(df['lon_diff'])
    df['abs_lat_diff'] = np.abs(df['lat_diff'])

    # Групповые статистики
    df['price_vendor_median'] = df.groupby('vendorid')['price'].transform('median')
    df['price_tariff_median'] = df.groupby('tariff')['price'].transform('median')
    df['price_vendor_tariff_median'] = df.groupby(['vendorid', 'tariff'])['price'].transform('median')
    df['price_hour_median'] = df.groupby('hour')['price'].transform('median')

    df['price_dev_vendor'] = df['price'] / (df['price_vendor_median'] + 0.001)
    df['price_dev_tariff'] = df['price'] / (df['price_tariff_median'] + 0.001)
    df['price_dev_vendor_tariff'] = df['price'] / (df['price_vendor_tariff_median'] + 0.001)
    df['price_dev_hour'] = df['price'] / (df['price_hour_median'] + 0.001)

    # Взаимодействия
    df['distance_squared'] = df['distance'] ** 2
    df['price_distance_ratio'] = df['price'] / (df['distance'] + 0.001)
    df['passenger_tariff'] = df['passenger_count'] * df['tariff']

    # Флаги аномалий
    df['negative_price'] = (df['price'] < 0).astype(int)
    df['zero_price'] = (df['price'] == 0).astype(int)
    df['very_high_price'] = (df['price'] > df['price'].quantile(0.99)).astype(int)
    df['zero_island_pickup'] = ((df['pickup_longitude'] == 0) & (df['pickup_latitude'] == 0)).astype(int)
    df['zero_island_dropoff'] = ((df['dropoff_longitude'] == 0) & (df['dropoff_latitude'] == 0)).astype(int)

    # Тарифные индикаторы
    df['is_econom'] = (df['tariff'] == 1).astype(int)
    df['is_luxury'] = (df['tariff'] >= 4).astype(int)
    df['is_multi_passenger'] = (df['passenger_count'] >= 3).astype(int)

    # Z-score цены за км внутри тарифа
    ppkm_mean = df.groupby('tariff')['price_per_km'].transform('mean')
    ppkm_std = df.groupby('tariff')['price_per_km'].transform('std')
    df['ppkm_zscore'] = (df['price_per_km'] - ppkm_mean) / (ppkm_std + 0.001)

    df['newbie_signal'] = df['is_econom'] * df['ppkm_zscore'].clip(0, 10)
    df['rich_signal'] = df['is_luxury'] * df['ppkm_zscore'].clip(0, 10)
    df['third_party_signal'] = df['is_multi_passenger'] * (-df['price_dev_vendor_tariff'].clip(-10, 0))
    df['price_extreme_high'] = (df['ppkm_zscore'] > 3).astype(int)
    df['price_extreme_low'] = (df['ppkm_zscore'] < -2).astype(int)
    df['econom_high_price'] = df['is_econom'] * df['price_extreme_high']
    df['luxury_high_price'] = df['is_luxury'] * df['price_extreme_high']

    # Зональная статистика
    df['pickup_zone_lon'] = (df['pickup_longitude'] * 100).round() / 100
    df['pickup_zone_lat'] = (df['pickup_latitude'] * 100).round() / 100
    zone_price = df.groupby(['pickup_zone_lon', 'pickup_zone_lat', 'tariff'])['price'].transform('median')
    df['zone_tariff_price_dev'] = df['price'] / (zone_price + 0.001)

    # Ключевые локации
    key_locations = {
        'JFK': (-73.7781, 40.6413),
        'LaGuardia': (-73.8740, 40.7769),
        'Newark': (-74.1745, 40.6895),
        'Grand_Central': (-73.9772, 40.7527),
        'Penn_Station': (-73.9936, 40.7506),
        'Wall_Street': (-74.0090, 40.7074),
        'Times_Square': (-73.9855, 40.7580),
        'Central_Park': (-73.9654, 40.7829),
        'Hilton_Midtown': (-73.9787, 40.7614),
        'Marriott_Marquis': (-73.9855, 40.7589),
    }

    for name, (lon, lat) in key_locations.items():
        df[f'dist_pickup_{name}'] = np.sqrt((df['pickup_longitude'] - lon)**2 + (df['pickup_latitude'] - lat)**2)
        df[f'dist_dropoff_{name}'] = np.sqrt((df['dropoff_longitude'] - lon)**2 + (df['dropoff_latitude'] - lat)**2)

    # Агрегированные расстояния
    df['dist_min_airport'] = df[['dist_pickup_JFK', 'dist_pickup_LaGuardia', 'dist_pickup_Newark']].min(axis=1)
    df['dist_min_station'] = df[['dist_pickup_Grand_Central', 'dist_pickup_Penn_Station']].min(axis=1)
    df['dist_min_hotel'] = df[['dist_pickup_Hilton_Midtown', 'dist_pickup_Marriott_Marquis']].min(axis=1)
    df['dist_min_wallstreet'] = df['dist_pickup_Wall_Street']
    df['near_airport'] = (df['dist_min_airport'] < 0.02).astype(int)
    df['near_station'] = (df['dist_min_station'] < 0.01).astype(int)
    df['near_hotel'] = (df['dist_min_hotel'] < 0.01).astype(int)

    return df

print("\nCreating features...")
train_fe = create_features(train)
test_fe = create_features(test)

# ==================== 3. Признаки ====================
FEATURES = [
    'vendorid', 'passenger_count',
    'pickup_longitude', 'pickup_latitude',
    'dropoff_longitude', 'dropoff_latitude',
    'price', 'tariff',
    'hour', 'day_of_week', 'day', 'month',
    'is_weekend', 'is_night', 'is_rush_hour',
    'distance', 'price_per_km', 'price_per_passenger', 'price_log',
    'lon_diff', 'lat_diff', 'abs_lon_diff', 'abs_lat_diff',
    'price_vendor_median', 'price_tariff_median',
    'price_vendor_tariff_median', 'price_hour_median',
    'price_dev_vendor', 'price_dev_tariff',
    'price_dev_vendor_tariff', 'price_dev_hour',
    'distance_squared', 'price_distance_ratio',
    'passenger_tariff',
    'negative_price', 'zero_price', 'very_high_price',
    'zero_island_pickup', 'zero_island_dropoff',
    'is_econom', 'is_luxury', 'is_multi_passenger',
    'ppkm_zscore', 'newbie_signal', 'rich_signal', 'third_party_signal',
    'price_extreme_high', 'price_extreme_low',
    'econom_high_price', 'luxury_high_price', 'zone_tariff_price_dev',
    'dist_min_airport', 'dist_min_station', 'dist_min_hotel',
    'dist_min_wallstreet', 'near_airport', 'near_station', 'near_hotel'
]

print(f"Total features: {len(FEATURES)}")

X = train_fe[FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0)
y = train_fe['fraud']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==================== 4. OOF кросс-валидация ====================
print("\nRunning OOF cross-validation...")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_probs = np.zeros(len(y))

for fold, (train_idx, val_idx) in enumerate(skf.split(X_scaled, y)):
    X_tr, X_val = X_scaled[train_idx], X_scaled[val_idx]
    y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

    scale_pos = (y_tr == 0).sum() / (y_tr == 1).sum()

    model = lgb.LGBMClassifier(
        n_estimators=500,
        max_depth=8,
        learning_rate=0.02,
        num_leaves=127,
        scale_pos_weight=scale_pos,
        subsample=0.8,
        colsample_bytree=0.7,
        random_state=42,
        verbose=-1,
        n_jobs=-1
    )
    model.fit(X_tr, y_tr)
    oof_probs[val_idx] = model.predict_proba(X_val)[:, 1]
    print(f"Fold {fold+1}/5 done")

# Подбор порога
best_mcc = -1
best_threshold = 0.5
for thr in np.arange(0.5, 0.999, 0.01):
    pred = (oof_probs >= thr).astype(int)
    mcc = matthews_corrcoef(y, pred)
    if mcc > best_mcc:
        best_mcc = mcc
        best_threshold = thr

print(f"\nOOF Best threshold: {best_threshold:.3f}, MCC: {best_mcc:.4f}")

# ==================== 5. Обучение на всех данных ====================
print("\nTraining final model...")
final_model = lgb.LGBMClassifier(
    n_estimators=1000,
    max_depth=8,
    learning_rate=0.015,
    num_leaves=127,
    min_child_samples=30,
    scale_pos_weight=(y == 0).sum() / (y == 1).sum(),
    subsample=0.8,
    colsample_bytree=0.7,
    reg_alpha=0.1,
    reg_lambda=0.1,
    random_state=42,
    verbose=-1,
    n_jobs=-1
)
final_model.fit(X_scaled, y)

# ==================== 6. Сохранение ====================
import joblib
joblib.dump(final_model, 'model.pkl')
joblib.dump(scaler, 'scaler.pkl')
np.save('features.npy', np.array(FEATURES))

print(f"\nModel saved! OOF MCC: {best_mcc:.4f}, Threshold: {best_threshold:.3f}")
