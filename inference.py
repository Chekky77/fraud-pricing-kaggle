"""
Inference для тестовых данных
"""
import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

def create_features(df):
    df = df.copy()
    df['pickup_datetime'] = pd.to_datetime(df['pickup_datetime'])
    df['hour'] = df['pickup_datetime'].dt.hour
    df['day_of_week'] = df['pickup_datetime'].dt.dayofweek
    df['day'] = df['pickup_datetime'].dt.day
    df['month'] = df['pickup_datetime'].dt.month
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    df['is_night'] = ((df['hour'] >= 22) | (df['hour'] <= 5)).astype(int)
    df['is_rush_hour'] = ((df['hour'] >= 7) & (df['hour'] <= 10)) | ((df['hour'] >= 17) & (df['hour'] <= 20))
    df['is_rush_hour'] = df['is_rush_hour'].astype(int)

    df['distance'] = np.sqrt((df['pickup_longitude'] - df['dropoff_longitude'])**2 + 
                             (df['pickup_latitude'] - df['dropoff_latitude'])**2)
    df['price_per_km'] = df['price'] / (df['distance'] + 0.001)
    df['price_per_passenger'] = df['price'] / (df['passenger_count'] + 0.001)
    df['price_log'] = np.log1p(df['price'].clip(lower=0))
    df['lon_diff'] = df['pickup_longitude'] - df['dropoff_longitude']
    df['lat_diff'] = df['pickup_latitude'] - df['dropoff_latitude']
    df['abs_lon_diff'] = np.abs(df['lon_diff'])
    df['abs_lat_diff'] = np.abs(df['lat_diff'])

    df['price_vendor_median'] = df.groupby('vendorid')['price'].transform('median')
    df['price_tariff_median'] = df.groupby('tariff')['price'].transform('median')
    df['price_vendor_tariff_median'] = df.groupby(['vendorid', 'tariff'])['price'].transform('median')
    df['price_hour_median'] = df.groupby('hour')['price'].transform('median')
    df['price_dev_vendor'] = df['price'] / (df['price_vendor_median'] + 0.001)
    df['price_dev_tariff'] = df['price'] / (df['price_tariff_median'] + 0.001)
    df['price_dev_vendor_tariff'] = df['price'] / (df['price_vendor_tariff_median'] + 0.001)
    df['price_dev_hour'] = df['price'] / (df['price_hour_median'] + 0.001)

    df['distance_squared'] = df['distance'] ** 2
    df['price_distance_ratio'] = df['price'] / (df['distance'] + 0.001)
    df['passenger_tariff'] = df['passenger_count'] * df['tariff']
    df['negative_price'] = (df['price'] < 0).astype(int)
    df['zero_price'] = (df['price'] == 0).astype(int)
    df['very_high_price'] = (df['price'] > df['price'].quantile(0.99)).astype(int)
    df['zero_island_pickup'] = ((df['pickup_longitude'] == 0) & (df['pickup_latitude'] == 0)).astype(int)
    df['zero_island_dropoff'] = ((df['dropoff_longitude'] == 0) & (df['dropoff_latitude'] == 0)).astype(int)

    df['is_econom'] = (df['tariff'] == 1).astype(int)
    df['is_luxury'] = (df['tariff'] >= 4).astype(int)
    df['is_multi_passenger'] = (df['passenger_count'] >= 3).astype(int)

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

    df['pickup_zone_lon'] = (df['pickup_longitude'] * 100).round() / 100
    df['pickup_zone_lat'] = (df['pickup_latitude'] * 100).round() / 100
    zone_price = df.groupby(['pickup_zone_lon', 'pickup_zone_lat', 'tariff'])['price'].transform('median')
    df['zone_tariff_price_dev'] = df['price'] / (zone_price + 0.001)

    key_locations = {
        'JFK': (-73.7781, 40.6413), 'LaGuardia': (-73.8740, 40.7769),
        'Newark': (-74.1745, 40.6895), 'Grand_Central': (-73.9772, 40.7527),
        'Penn_Station': (-73.9936, 40.7506), 'Wall_Street': (-74.0090, 40.7074),
        'Times_Square': (-73.9855, 40.7580), 'Central_Park': (-73.9654, 40.7829),
        'Hilton_Midtown': (-73.9787, 40.7614), 'Marriott_Marquis': (-73.9855, 40.7589),
    }
    for name, (lon, lat) in key_locations.items():
        df[f'dist_pickup_{name}'] = np.sqrt((df['pickup_longitude'] - lon)**2 + (df['pickup_latitude'] - lat)**2)
        df[f'dist_dropoff_{name}'] = np.sqrt((df['dropoff_longitude'] - lon)**2 + (df['dropoff_latitude'] - lat)**2)

    df['dist_min_airport'] = df[['dist_pickup_JFK', 'dist_pickup_LaGuardia', 'dist_pickup_Newark']].min(axis=1)
    df['dist_min_station'] = df[['dist_pickup_Grand_Central', 'dist_pickup_Penn_Station']].min(axis=1)
    df['dist_min_hotel'] = df[['dist_pickup_Hilton_Midtown', 'dist_pickup_Marriott_Marquis']].min(axis=1)
    df['dist_min_wallstreet'] = df['dist_pickup_Wall_Street']
    df['near_airport'] = (df['dist_min_airport'] < 0.02).astype(int)
    df['near_station'] = (df['dist_min_station'] < 0.01).astype(int)
    df['near_hotel'] = (df['dist_min_hotel'] < 0.01).astype(int)

    return df

# Загрузка модели
model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')
FEATURES = np.load('features.npy', allow_pickle=True).tolist()

# Загрузка и обработка теста
test = pd.read_csv('data/test.csv')
test = test.rename(columns={'target': 'price'})
test_fe = create_features(test)

X_test = test_fe[FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0)
X_test_scaled = scaler.transform(X_test)

# Предсказания
y_prob = model.predict_proba(X_test_scaled)[:, 1]
y_pred = (y_prob >= 0.96).astype(int)

# Сохранение
submission = pd.DataFrame({
    'purchase_id': test['purchase_id'],
    'fraud': y_pred
})
submission.to_csv('submission.csv', index=False)
print(f"Saved! Fraud: {y_pred.sum()} ({y_pred.mean()*100:.2f}%)")
