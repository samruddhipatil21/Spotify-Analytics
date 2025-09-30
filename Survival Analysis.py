# --- 1. Import libraries and mount Google Drive ---
!pip install lifelines -qqq

import pandas as pd
import numpy as np
from google.colab import drive
import os

import matplotlib.pyplot as plt
import seaborn as sns
import seaborn as sns
from lifelines import KaplanMeierFitter
from lifelines import CoxPHFitter

drive.mount('/content/drive')

tracks_file_path = '/content/drive/My Drive/Spotify/tracks.csv'
artists_file_path = '/content/drive/My Drive/Spotify/artists.csv'



tracks_df = pd.read_csv(tracks_file_path)
artists_df = pd.read_csv(artists_file_path)

print(tracks_df.head(2))
print('\n')
print(artists_df.head(2))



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
tracks_df['release_date'] = pd.to_datetime(tracks_df['release_date'], errors='coerce')

print("Initial processing complete.")
print("-" * 70)



artists_df = artists_df.rename(columns={
    'id': 'artist_id',
    'popularity': 'artist_popularity',
    'followers': 'artist_followers',
    'genres' : 'artist_genres'
})

tracks_df = tracks_df.rename(columns={
    'id': 'track_id',
    'popularity': 'track_popularity'
})


# --- 2. Data Preparation for Artist Longevity Analysis Block (MODIFIED for Top N Genres) ---
from collections import Counter # New import for counting genre frequencies

print("\n--- 2. Data Preparation for Artist Longevity Analysis (MODIFIED for Top N Genres) ---")

# Group by artist to find their first and last observed release dates
artist_longevity_df = tracks_df.groupby('main_artist_id')['release_date'].agg(
    first_release_date=('min'),
    last_release_date=('max')
).reset_index()

# Calculate observed longevity (in days)
artist_longevity_df['observed_longevity_days'] = (
    artist_longevity_df['last_release_date'] - artist_longevity_df['first_release_date']
).dt.days

# Drop artists with single release or no valid dates (longevity = 0 or NaN)
artist_longevity_df = artist_longevity_df[artist_longevity_df['observed_longevity_days'] >= 0].copy()

# --- NEW LOGIC FOR DEFINING 'EVENT' ---
# Find the absolute latest release date in the entire dataset
overall_latest_release_date = tracks_df['release_date'].max()

# Define the inactivity threshold (e.g., 3 years = 1095 days)
INACTIVITY_THRESHOLD_DAYS = 3 * 365.25 # 3 years

# Determine if an artist is an 'event' (career effectively ended) or 'censored'
artist_longevity_df['time_since_last_release'] = (overall_latest_release_date - artist_longevity_df['last_release_date']).dt.days

artist_longevity_df['event_observed'] = np.where(
    artist_longevity_df['time_since_last_release'] > INACTIVITY_THRESHOLD_DAYS,
    1,  # Event: Artist considered inactive/career ended
    0   # Censored: Artist potentially still active or too recent to tell
)

# For artists who have only one release and are now inactive, their longevity might be 0.
# If they have only one release and are considered an event, their time to event is 0.
# lifelines duration cannot be 0 for event_observed=1, so set to 1.
artist_longevity_df.loc[(artist_longevity_df['observed_longevity_days'] == 0) & (artist_longevity_df['event_observed'] == 1), 'observed_longevity_days'] = 1

# Merge with artist features (using 'id' from artists_df for joining)
artist_survival_df = pd.merge(
    artist_longevity_df,
    artists_df[['artist_id', 'artist_popularity', 'artist_followers', 'artist_genres']],
    left_on='main_artist_id',
    right_on='artist_id',
    how='inner'
)

# Helper function for cleaning genres (used inline)
def _clean_genres(genre_str):
    if pd.isna(genre_str) or not isinstance(genre_str, str):
        return []
    try:
        genres_list = ast.literal_eval(genre_str)
        return [g.strip().replace(' ', '_') for g in genres_list if g.strip()]
    except (ValueError, SyntaxError):
        return []

artist_survival_df['parsed_genres'] = artist_survival_df['artist_genres'].apply(_clean_genres)

# --- NEW LOGIC FOR TOP N GENRES ---
TOP_N_GENRES = 50 # Adjust this number based on your dataset and available RAM

# Flatten the list of parsed genres and count frequencies
all_genres = [genre for sublist in artist_survival_df['parsed_genres'] for genre in sublist]
genre_counts = Counter(all_genres)

# Get the most common genres
most_common_genres = [genre for genre, count in genre_counts.most_common(TOP_N_GENRES)]

# Create dummy variables only for the most common genres
for genre in most_common_genres:
    artist_survival_df[f'genre_{genre}'] = artist_survival_df['parsed_genres'].apply(lambda x: 1 if genre in x else 0)

# Explicitly delete intermediate DataFrames to free memory
del artist_longevity_df
del tracks_df
del artists_df

print(f"Artist Survival DataFrame prepared. One-hot encoded for top {TOP_N_GENRES} genres.")
print("Artist Survival DataFrame head (key columns and some genre columns):\n",
      artist_survival_df[['main_artist_id', 'first_release_date', 'last_release_date',
                          'observed_longevity_days', 'time_since_last_release', 'event_observed',
                          'artist_popularity', 'artist_followers'] + [f'genre_{g}' for g in most_common_genres[:3]] # Show first 3 genre columns if they exist
      ].head(10))
print(f"\nNumber of 'Events' (Inactive Artists): {artist_survival_df['event_observed'].sum()}")
print(f"Number of 'Censored' Artists: {(artist_survival_df['event_observed'] == 0).sum()}")
print("-" * 70)


# --- 3. Kaplan-Meier Survival Curve (Descriptive Analysis) Block ---
print("\n--- 3. Kaplan-Meier Survival Curve (Descriptive Analysis) ---")

if artist_survival_df.empty or 'observed_longevity_days' not in artist_survival_df.columns:
    print("No valid data for Kaplan-Meier analysis. Skipping this block.")
else:
    kmf = KaplanMeierFitter()
    T = artist_survival_df['observed_longevity_days']
    E = artist_survival_df['event_observed']

    # Plot overall survival function
    plt.figure(figsize=(10, 6))
    if E.sum() > 0: # Only plot if there's at least one event
        kmf.fit(T, event_observed=E)
        kmf.plot_survival_function()
        plt.title('Kaplan-Meier Survival Curve for Artist Longevity (Observed Days)')
        plt.xlabel('Time (Days from First Release)')
        plt.ylabel('Probability of Survival (Observed Activity)')
        plt.grid(True)
        plt.show()
    else:
        print("No 'events' (inactive artists) were defined with the current threshold. Kaplan-Meier curve will remain flat.")
        print("Consider adjusting INACTIVITY_THRESHOLD_DAYS if you expect to see events.")


    # Segment by popularity groups if enough data and events exist
    popularity_median = artist_survival_df['artist_popularity'].median()
    artist_survival_df['popularity_group'] = artist_survival_df['artist_popularity'].apply(
        lambda x: 'High Popularity' if x >= popularity_median else 'Low Popularity'
    )

    if len(artist_survival_df['popularity_group'].unique()) > 1 and E.sum() > 0:
        plt.figure(figsize=(10, 6))
        for name, group in artist_survival_df.groupby('popularity_group'):
            if not group.empty and group['event_observed'].sum() > 0: # Ensure group has data AND events
                kmf.fit(group['observed_longevity_days'], event_observed=group['event_observed'], label=name)
                kmf.plot_survival_function()
            else:
                print(f"Skipping K-M plot for '{name}' group: insufficient data or no events.")
        plt.title('Kaplan-Meier Survival Curves by Artist Popularity Group')
        plt.xlabel('Time (Days from First Release)')
        plt.ylabel('Probability of Survival (Observed Activity)')
        plt.grid(True)
        plt.legend()
        plt.show()
    elif len(artist_survival_df['popularity_group'].unique()) <= 1:
        print("Not enough variation in 'artist_popularity' to create distinct groups for K-M plot.")
    elif E.sum() == 0:
        print("No 'events' (inactive artists) were defined, so group Kaplan-Meier curves will remain flat.")


    print("The Kaplan-Meier curve now shows the probability of an artist *remaining active* (i.e., not meeting the inactivity threshold) over time.")
    print("The drops indicate when artists are considered to have become 'inactive' based on the defined threshold.")
print("-" * 70)



# --- 4. Cox Proportional Hazards Model (Inferential Analysis) Block ---
# This is the requested section for CoxPH.
print("\n--- 4. Cox Proportional Hazards Model (Inferential Analysis) ---")

# Define features for the Cox model (covariates)
cox_features = [
    'artist_popularity',
    'artist_followers'
] + [f'genre_{g}' for g in most_common_genres if f'genre_{g}' in artist_survival_df.columns]

# Include 'observed_longevity_days' (duration) and 'event_observed' in the DataFrame for Cox model
cox_model_df = artist_survival_df[['observed_longevity_days', 'event_observed'] + cox_features].copy()

# Drop rows with any NaN values that might prevent model fitting
cox_model_df.dropna(inplace=True)

# Ensure all feature columns are numeric. Coerce non-numeric to NaN and then drop, or fill
for col in cox_features:
    if col in cox_model_df.columns:
        cox_model_df[col] = pd.to_numeric(cox_model_df[col], errors='coerce')
# After coercing, drop any new NaNs that might have resulted
cox_model_df.dropna(subset=cox_features, inplace=True)

# Ensure longevity is positive for survival analysis
cox_model_df = cox_model_df[cox_model_df['observed_longevity_days'] > 0].copy()

if cox_model_df.empty or cox_model_df['event_observed'].sum() == 0:
    print("Not enough valid data or no 'events' (inactive artists) to fit Cox Proportional Hazards Model. Skipping this block.")
    print("Ensure there are artists marked as 'events' (event_observed=1) and sufficient data.")
else:
    cph = CoxPHFitter()

    try:
        cph.fit(cox_model_df, duration_col='observed_longevity_days', event_col='event_observed')
        print("\nCox Proportional Hazards Model Fitted Successfully.")
        print("\nModel Summary (Hazard Ratios and P-values):")
        cph.print_summary()

    except Exception as e:
        print(f"Error fitting Cox Proportional Hazards Model: {e}")
        print("Common issues: all events censored (event_col has no 1s), collinearity, or non-numeric data.")

print("-" * 70)
