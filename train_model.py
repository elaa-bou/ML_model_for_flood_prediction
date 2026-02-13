"""
Flood Prediction Model Training Script
This script trains the model and saves it to disk for use in the Streamlit app
"""

import numpy as np
import pandas as pd
import warnings
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks

warnings.filterwarnings("ignore")

print("=" * 60)
print("FLOOD PREDICTION MODEL TRAINING")
print("=" * 60)

# ============================================================================
# 1. LOAD DATA
# ============================================================================
print("\n1. Loading data...")
train = pd.read_csv("train (4).csv")
print(f"   ✓ Training data loaded: {train.shape}")

# ============================================================================
# 2. PREPARE DATA
# ============================================================================
print("\n2. Preparing data...")

TARGET = "FloodProbability"
ID_COL = "id"

all_features = [c for c in train.columns if c not in [ID_COL, TARGET]]

X_full = train[all_features].copy()
y_full = train[TARGET].copy()

# Handle missing values
train_medians = {}
for col in X_full.columns:
    med = X_full[col].median()
    train_medians[col] = 0 if pd.isna(med) else med
    X_full[col].fillna(train_medians[col], inplace=True)

X_full = X_full.replace([np.inf, -np.inf], 0).fillna(0)

mask = ~y_full.isna()
X_full = X_full[mask]
y_full = y_full[mask]
y_full = y_full.clip(0.001, 0.999)

print(f"   ✓ Clean data shape: {X_full.shape}")

# ============================================================================
# 3. FEATURE ENGINEERING
# ============================================================================
print("\n3. Creating features...")

# Select top features by variance
TOP_COLS = (
    X_full.var()
    .sort_values(ascending=False)
    .head(15)
    .index
    .tolist()
)

print(f"   ✓ Top {len(TOP_COLS)} features selected")

def create_fast_features(df, top_cols):
    """Create interaction and polynomial features"""
    df_new = df.copy()

    # Pairwise interactions (top 5)
    for i in range(5):
        for j in range(i + 1, 5):
            df_new[f"int_{i}_{j}"] = df[top_cols[i]] * df[top_cols[j]]

    # Squared terms
    for col in top_cols:
        df_new[f"{col}_sq"] = df[col] ** 2

    # Row-wise stats
    mat = df[top_cols].values
    df_new["mean"] = mat.mean(axis=1)
    df_new["std"] = mat.std(axis=1)
    df_new["max"] = mat.max(axis=1)

    return df_new

X_enhanced = create_fast_features(X_full, TOP_COLS)
X_enhanced = X_enhanced.replace([np.inf, -np.inf], 0).fillna(0)

print(f"   ✓ Enhanced features created: {X_enhanced.shape[1]} features")

# ============================================================================
# 4. SPLIT AND SCALE DATA
# ============================================================================
print("\n4. Splitting and scaling data...")

X_train, X_val, y_train, y_val = train_test_split(
    X_enhanced, y_full, test_size=0.15, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

print(f"   ✓ Train set: {X_train_scaled.shape}")
print(f"   ✓ Validation set: {X_val_scaled.shape}")

# ============================================================================
# 5. TRAIN ENSEMBLE MODELS
# ============================================================================
print("\n5. Training ensemble models...")

def create_efficient_nn(input_dim):
    """Create a neural network model"""
    model = keras.Sequential([
        layers.Dense(256, activation="relu", input_shape=(input_dim,)),
        layers.BatchNormalization(),
        layers.Dropout(0.30),

        layers.Dense(128, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.25),

        layers.Dense(64, activation="relu"),
        layers.Dropout(0.20),

        layers.Dense(1, activation="linear")
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="mse"
    )
    return model

models = []
val_scores = []

for idx, seed in enumerate([42, 123, 456], 1):
    print(f"\n   Training model {idx}/3 (seed={seed})...")

    tf.random.set_seed(seed)
    np.random.seed(seed)

    model = create_efficient_nn(X_train_scaled.shape[1])

    early_stop = callbacks.EarlyStopping(
        monitor="val_loss",
        patience=20,
        restore_best_weights=True,
        verbose=0
    )

    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=8,
        min_lr=1e-5,
        verbose=0
    )

    history = model.fit(
        X_train_scaled, y_train,
        validation_data=(X_val_scaled, y_val),
        epochs=200,
        batch_size=256,
        callbacks=[early_stop, reduce_lr],
        verbose=0
    )

    val_pred = model.predict(X_val_scaled, verbose=0).flatten()
    rmse = np.sqrt(mean_squared_error(y_val, val_pred))

    print(f"      ✓ Validation RMSE: {rmse:.6f}")
    print(f"      ✓ Epochs trained: {len(history.history['loss'])}")

    models.append(model)
    val_scores.append(rmse)

# Calculate ensemble predictions
print("\n   Calculating ensemble predictions...")
preds = []
for model in models:
    p = model.predict(X_val_scaled, verbose=0).flatten()
    preds.append(np.clip(p, 0, 1))

order = np.argsort(val_scores)
ensemble_pred = (
    0.5 * preds[order[0]] +
    0.3 * preds[order[1]] +
    0.2 * preds[order[2]]
)

# Calculate final metrics
ensemble_rmse = np.sqrt(mean_squared_error(y_val, ensemble_pred))
ensemble_mae = mean_absolute_error(y_val, ensemble_pred)
ensemble_r2 = r2_score(y_val, ensemble_pred)

print("\n   " + "=" * 50)
print("   ENSEMBLE MODEL PERFORMANCE")
print("   " + "=" * 50)
print(f"   Validation RMSE: {ensemble_rmse:.6f}")
print(f"   Validation MAE:  {ensemble_mae:.6f}")
print(f"   Validation R²:   {ensemble_r2:.6f}")
print("   " + "=" * 50)

# ============================================================================
# 6. SAVE MODELS AND METADATA
# ============================================================================
print("\n6. Saving model files...")

# Save all three models
for idx, model in enumerate(models, 1):
    model_filename = f'flood_model_{idx}.keras'
    model.save(model_filename)
    print(f"   ✓ Model {idx} saved as: {model_filename}")

# Save the scaler
scaler_filename = 'scaler.pkl'
joblib.dump(scaler, scaler_filename)
print(f"   ✓ Scaler saved as: {scaler_filename}")

# Save model metadata
model_info = {
    'all_features': all_features,
    'TOP_COLS': TOP_COLS,
    'train_medians': train_medians,
    'val_scores': val_scores,
    'feature_names': X_enhanced.columns.tolist(),
    'ensemble_rmse': ensemble_rmse,
    'ensemble_mae': ensemble_mae,
    'ensemble_r2': ensemble_r2,
    'individual_rmse': [val_scores[i] for i in order],
    'model_order': order.tolist(),
    'n_features_original': len(all_features),
    'n_features_enhanced': X_enhanced.shape[1]
}

info_filename = 'model_info.pkl'
joblib.dump(model_info, info_filename)
print(f"   ✓ Model info saved as: {info_filename}")

# ============================================================================
# 7. SUMMARY
# ============================================================================
print("\n" + "=" * 60)
print("MODEL TRAINING COMPLETE!")
print("=" * 60)

print("\n📊 TRAINING SUMMARY:")
print(f"   • Models trained: 3")
print(f"   • Features used: {X_enhanced.shape[1]}")
print(f"   • Training samples: {X_train_scaled.shape[0]}")
print(f"   • Validation samples: {X_val_scaled.shape[0]}")

print("\n📈 MODEL PERFORMANCE:")
print(f"   • Best individual RMSE: {min(val_scores):.6f}")
print(f"   • Ensemble RMSE: {ensemble_rmse:.6f}")
print(f"   • Ensemble MAE: {ensemble_mae:.6f}")
print(f"   • Ensemble R²: {ensemble_r2:.6f}")

print("\n💾 SAVED FILES:")
print("   • flood_model_1.keras")
print("   • flood_model_2.keras")
print("   • flood_model_3.keras")
print("   • scaler.pkl")
print("   • model_info.pkl")

print("\n🚀 NEXT STEP:")
print("   Run the Streamlit app with:")
print("   streamlit run app.py")

print("=" * 60)