# --- 1. Import libraries and mount Google Drive ---

import pandas as pd
import numpy as np
from google.colab import drive
import os

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler # Added for scaling
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, roc_curve, confusion_matrix
import statsmodels.api as sm

drive.mount('/content/drive')

tracks_file_path = '/content/drive/My Drive/Spotify/tracks.csv'
artists_file_path = '/content/drive/My Drive/Spotify/artists.csv'


# --- 2. Load data ---

tracks_df = pd.read_csv(tracks_file_path)
artists_df = pd.read_csv(artists_file_path)

print(tracks_df.head(2))
print('\n')
print(artists_df.head(2))


# --- 3. Parse main artist ID from tracks_df ---

import ast

def parse_id_artists(id_artists_str):
    if pd.isna(id_artists_str) or not isinstance(id_artists_str, str):
        return None
    try:
        artists_list = ast.literal_eval(id_artists_str)
        if artists_list and isinstance(artists_list, list):
            return artists_list[0]
    except (ValueError, SyntaxError):
        pass
    return None

tracks_df['main_artist_id'] = tracks_df['id_artists'].apply(parse_id_artists)


# --- 4. Rename columns for clarity before merging ---

artists_df = artists_df.rename(columns={
    'id': 'artist_id',
    'popularity': 'artist_popularity',
    'followers': 'artist_followers'
})

tracks_df = tracks_df.rename(columns={
    'id': 'track_id',
    'popularity': 'track_popularity'
})


# --- 5. Merge tracks and artists data ---

merged_df = pd.merge(
    tracks_df,
    artists_df[['artist_id', 'artist_popularity', 'artist_followers']],
    left_on='main_artist_id',
    right_on='artist_id',
    how='left'
)

# Handle potential missing artist info after merge (if artists were not found)
merged_df['artist_popularity'] = merged_df['artist_popularity'].fillna(merged_df['artist_popularity'].median())
merged_df['artist_followers'] = merged_df['artist_followers'].fillna(merged_df['artist_followers'].median())
# Ensure followers is numerical, as it might still be dict if not handled in artists_df rename logic
# (although your rename logic already addresses this if 'followers' column is fully dict before rename)
merged_df['artist_followers'] = merged_df['artist_followers'].apply(lambda x: x['total'] if isinstance(x, dict) else x)


print("\nMerged DataFrame head:")
print(merged_df[['track_id', 'track_popularity', 'artist_popularity', 'artist_followers', 'danceability']].head())
print(f"Merged DataFrame shape: {merged_df.shape}")
print("-" * 70)


# --- 6. Define NEW target variable ('is_hit_new') based on specified columns ---

print("--- Defining NEW Target Variable ('is_hit_new') ---")

# Columns to use for calculating the new 'is_hit_new' target
columns_for_new_hit = [
    'track_popularity',
    'artist_popularity',
    'artist_followers',
    'danceability',
    'energy'
]

# Create a temporary DataFrame for calculation to avoid modifying original columns directly
temp_df_for_hit_calc = merged_df[columns_for_new_hit].copy()

# Fill NaNs in these specific columns with their median before scaling for composite score
for col in columns_for_new_hit:
    if temp_df_for_hit_calc[col].isnull().any():
        median_val = temp_df_for_hit_calc[col].median()
        temp_df_for_hit_calc[col].fillna(median_val, inplace=True)

# Scale these features for a balanced composite score
scaler_for_new_hit_calc = StandardScaler()
scaled_features_for_new_hit = scaler_for_new_hit_calc.fit_transform(temp_df_for_hit_calc)
scaled_df_for_new_hit = pd.DataFrame(scaled_features_for_new_hit, columns=columns_for_new_hit, index=temp_df_for_hit_calc.index)

# Calculate a composite "hit score" (sum of scaled features)
merged_df['composite_hit_score'] = scaled_df_for_new_hit.sum(axis=1)

# Define 'is_hit_new' based on the median of the composite score
# Using the median helps create a more balanced binary target distribution
hit_threshold_new = merged_df['composite_hit_score'].median()
merged_df['is_hit_new'] = (merged_df['composite_hit_score'] >= hit_threshold_new).astype(int)

# Keeping the original 'is_hit' (based on track_popularity 75th percentile) for reference
# This is from your provided code, but 'is_hit_new' will be the target for the model
popularity_threshold = merged_df['track_popularity'].quantile(0.75)
merged_df['is_hit'] = (merged_df['track_popularity'] >= popularity_threshold).astype(int)


print(f"New 'is_hit_new' target calculated. Composite score threshold: {hit_threshold_new:.2f}")
print("Distribution of 'is_hit_new':\n", merged_df['is_hit_new'].value_counts())
print("-" * 70)


# --- 7. EDA and additional visualizations ---

print("--- Exploratory Data Analysis (EDA) ---")

# Distribution of track popularity
plt.figure(figsize=(10, 5))
sns.histplot(merged_df['track_popularity'], bins=50, kde=True, color='green')
plt.axvline(popularity_threshold, color='red', linestyle='--', label='Original Hit Threshold (75th percentile)')
plt.title('Track Popularity Distribution')
plt.xlabel('Track Popularity')
plt.ylabel('Frequency')
plt.legend()
plt.show()

# Distribution of danceability, colored by is_hit_new (NEW TARGET)
plt.figure(figsize=(10, 5))
sns.boxplot(x='is_hit_new', y='danceability', data=merged_df, palette='Set2')
plt.title('Danceability by New Hit (is_hit_new) vs. Not New Hit')
plt.xlabel('Is Hit New (0=No, 1=Yes)')
plt.ylabel('Danceability')
plt.show()

# Correlation heatmap - Now includes 'is_hit_new' as well
plt.figure(figsize=(12, 10))
numeric_cols = [
    'danceability', 'energy', 'loudness', 'speechiness', 'acousticness',
    'instrumentalness', 'liveness', 'valence', 'tempo', 'duration_ms',
    'artist_popularity', 'artist_followers', 'track_popularity', 'is_hit_new' # Added is_hit_new
]
corr_matrix = merged_df[numeric_cols].corr()

sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm')
plt.title('Correlation Heatmap with All Features and New Target')
plt.show()



# --- 8. Feature selection and preprocessing (Using ALL features, predicting is_hit_new) ---

print("--- Feature Selection and Preprocessing (Using ALL Original Features for Model) ---")

# Define ALL 12 original features for the logistic regression model
features = [
    'danceability', 'energy', 'loudness', 'speechiness', 'acousticness',
    'instrumentalness', 'liveness', 'valence', 'tempo', 'duration_ms',
    'artist_popularity', 'artist_followers'
]

# Set the target variable to the newly calculated 'is_hit_new'
target = 'is_hit_new'

# Filter model_df to ensure all required columns for X and y are present and have no NaNs
# Dropna is applied on the columns used as features AND the target column
model_df = merged_df.dropna(subset=features + [target])

initial_rows = merged_df.shape[0]
rows_after_na = model_df.shape[0]
if initial_rows - rows_after_na > 0:
    print(f"Dropped {initial_rows - rows_after_na} rows due to missing values.")

if model_df.empty:
    print("Error: No data remaining after dropping missing values.")
    X = pd.DataFrame()
    y = pd.Series()
else:
    X = model_df[features]
    y = model_df[target]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled_df = pd.DataFrame(X_scaled, columns=features, index=X.index)

    print("Features (ALL original) and target ('is_hit_new') prepared. Example:")
    print(X_scaled_df.head())
    print(y.head())

print("-" * 70)


# --- 9. Logistic Regression model training and evaluation ---

print("--- Logistic Regression Model Training and Evaluation ---")

if not X.empty:
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled_df, y, test_size=0.3, random_state=42, stratify=y
    )
    print(f"Train samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")

    model = LogisticRegression(random_state=42, solver='liblinear')
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    auc_score = roc_auc_score(y_test, y_pred_proba)
    print(f"ROC-AUC Score: {auc_score:.4f}")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Not Hit', 'Hit'],
                yticklabels=['Not Hit', 'Hit'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.show()

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, label=f'ROC curve (AUC = {auc_score:.2f})')
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
    plt.title('ROC Curve')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend()
    plt.grid(True)
    plt.show()

else:
    print("Skipping model training and evaluation due to empty data.")

print("-" * 70)


# --- 10. Statistical Inference (using statsmodels) ---

print("--- Statistical Inference (using statsmodels) ---")

if not X.empty:
    X_train_sm = sm.add_constant(X_train)

    logit_model = sm.Logit(y_train, X_train_sm)
    result = logit_model.fit(disp=False) # disp=False to suppress iteration output
    print("\nStatsmodels Logistic Regression Summary (predicting 'is_hit_new'):")
    print(result.summary())

    print("\n--- Interpretation of Individual Feature P-values ---")
    print("P-value (P>|z|) < 0.05 (commonly) suggests statistical significance.")
    print("----------------------------------------------------------------")
    print(result.pvalues.sort_values(ascending=True))
    print("----------------------------------------------------------------")

    print("\n--- Interpretation for Overall Model Hypothesis ---")
    print("Look at the 'P(Omnibus)' or 'Prob(Chi-squared)' from the Omnibus Test in the summary.")
    print("If this p-value is < 0.05, you can reject the overall null hypothesis that all coefficients are zero.")
    print("This indicates that your model, as a whole, is statistically significant.")

else:
    print("Skipping statistical inference due to empty data.")

print("-" * 70)


# --- 11. Interpretation of results ---

print("--- Interpretation and Feature Importance ---")

if 'model' in locals() and not X.empty:
    coef_df = pd.DataFrame({
        'Feature': X_train.columns,
        'Coefficient': model.coef_[0]
    }).sort_values(by='Coefficient', ascending=False)

    print(coef_df)

    plt.figure(figsize=(10, 7))
    sns.barplot(x='Coefficient', y='Feature', data=coef_df, palette='coolwarm')
    plt.title('Feature Coefficients in Logistic Regression (Predicting is_hit_new)')
    plt.xlabel('Coefficient Value')
    plt.ylabel('Feature')
    plt.show()

print("-" * 70)