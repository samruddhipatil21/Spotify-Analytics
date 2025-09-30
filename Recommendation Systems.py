import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
import re
import pandas as pd
import os
import numpy as np
from google.colab import drive
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns


# --- 1. Mock Data Loading ---
# Create a DataFrame that mimics the structure of your uploaded image.
# In a real scenario, you would load your data from a CSV or other file.

drive.mount('/content/drive')

file_path = '/content/drive/My Drive/Spotify/songs_with_processed_lyrics_data.csv'

# If it's in a subfolder, e.g., 'My_NLP_Project'
# file_path = '/content/drive/MyDrive/My_NLP_Project/songs_with_processed_lyrics_data.csv'


# --- Step 3: Load the data into a DataFrame ---
try:
    df = pd.read_csv(file_path)
    print(f"Successfully loaded data from: {file_path}\n")

    # --- Step 4: Display the top 5 rows ---
    print("Top 5 rows of the DataFrame:")
    print(df.head())

except FileNotFoundError:
    print(f"Error: The file '{file_path}' was not found.")
    print("Please ensure:")
    print("1. Google Drive is mounted.")
    print("2. The 'file_path' variable points to the correct location and file name on your Google Drive.")
except Exception as e:
    print(f"An error occurred while loading the DataFrame: {e}")


# Clean up the 'artists' column to extract the artist name
df['artists'] = df['artists'].apply(lambda x: x.strip("[]'").split("', '")[0])

# --- Preprocessing for problematic characters in names and artists ---
def clean_text_for_plot(text):
    """Removes problematic characters for matplotlib and ensures string type."""
    if pd.isna(text):
        return ""
    text = str(text)
    # Option 1: Remove special characters (e.g., '$', '#', '^')
    # text = re.sub(r'[$\\#^]', '', text)
    # Option 2: Escape special characters for matplotlib (more robust if you want to keep them)
    text = text.replace('$', r'\$').replace('#', r'\#').replace('_', r'\_')
    return text

df['name'] = df['name'].apply(clean_text_for_plot)
df['artists'] = df['artists'].apply(clean_text_for_plot)


# Define numerical features for similarity calculation
numerical_features = [
    'danceability', 'energy', 'loudness', 'speechiness', 'acousticness',
    'instrumentalness', 'liveness', 'valence', 'tempo', 'duration_ms'
]

# Handle potential NaN values by filling with the mean of each column
for feature in numerical_features:
    if df[feature].isnull().any():
        df[feature] = df[feature].fillna(df[feature].mean())

# Scale numerical features
scaler = StandardScaler()
df_scaled_features = scaler.fit_transform(df[numerical_features])
df_scaled = pd.DataFrame(df_scaled_features, columns=numerical_features, index=df.index)

# Add 'id', 'name', and 'artists' back to the scaled DataFrame for easy lookup
df_scaled['id'] = df['id']
df_scaled['name'] = df['name']
df_scaled['artists'] = df['artists']

# --- 2. Artist Profile Creation & Song Similarity ---

def get_artist_profile_vector(artist_name, df_scaled_data, features):
    """
    Calculates the average feature vector for a given artist.
    """
    artist_songs = df_scaled_data[df_scaled_data['artists'] == artist_name]
    if artist_songs.empty:
        print(f"Error: Artist '{artist_name}' not found or has no songs.")
        return None
    
    # Calculate the mean of the scaled features for all songs by this artist
    artist_profile = artist_songs[features].mean(axis=0)
    return artist_profile.values.reshape(1, -1) # Reshape for cosine_similarity


def recommend_songs_from_liked_artist(liked_artist, df_scaled_data, num_recommendations=10):
    """
    Recommends songs and artists based on a liked artist's profile.
    """
    # 1. Get the profile of the liked artist
    liked_artist_profile = get_artist_profile_vector(liked_artist, df_scaled_data, numerical_features)
    if liked_artist_profile is None:
        return pd.DataFrame()

    # 2. Calculate similarity of ALL songs to the liked artist's profile
    all_songs_features = df_scaled_data[numerical_features].values
    similarities = cosine_similarity(liked_artist_profile, all_songs_features).flatten()
    
    df_scaled_data['similarity_to_liked_artist'] = similarities

    # 3. Filter out songs by the liked artist themselves, and sort by similarity
    recommendations = df_scaled_data[df_scaled_data['artists'] != liked_artist].copy()
    recommendations = recommendations.sort_values(by='similarity_to_liked_artist', ascending=False)
    
    # Select top recommendations
    top_recommendations = recommendations.head(num_recommendations).copy()

    return top_recommendations[['id', 'name', 'artists', 'similarity_to_liked_artist'] + numerical_features]


# --- 3. Dimensionality Reduction for Visualization ---

# Apply PCA to the scaled numerical features of ALL songs
pca = PCA(n_components=2)
all_songs_pca_components = pca.fit_transform(df_scaled[numerical_features])

# Create a DataFrame for plotting
plot_df = pd.DataFrame(data=all_songs_pca_components, columns=['PCA Component 1', 'PCA Component 2'])
plot_df['Song Name'] = df['name']
plot_df['Artist'] = df['artists']
plot_df['id'] = df['id'] # Keep ID for lookup if needed


# --- 4. Example Usage and Bubble Chart Visualization ---

# Define the artist you like
liked_artist_name = 'HELLYEAH' # You can change this to any artist in your data
# Ensure the liked_artist_name is also cleaned for comparison
liked_artist_name_cleaned = clean_text_for_plot(liked_artist_name)


print(f"--- Recommending songs and artists similar to '{liked_artist_name_cleaned}' ---")

# Get recommendations and add the similarity score to the plot_df
# Pass the cleaned artist name to the recommendation function
recommended_info = recommend_songs_from_liked_artist(liked_artist_name_cleaned, df_scaled, num_recommendations=15)

if not recommended_info.empty:
    print(f"\nTop Recommendations (excluding {liked_artist_name_cleaned}):")
    print(recommended_info[['name', 'artists', 'similarity_to_liked_artist']])

    # Merge similarity scores back to the plot_df for visualization
    # Initialize similarity column in plot_df to 0.0 for all songs
    plot_df['similarity_to_liked_artist'] = 0.0
    
    # Update similarity for songs that received a score
    for index, row in recommended_info.iterrows():
        # Find the original index in df_scaled to match with plot_df's index
        original_idx = df_scaled[df_scaled['id'] == row['id']].index[0]
        plot_df.loc[original_idx, 'similarity_to_liked_artist'] = row['similarity_to_liked_artist']

    # For the liked artist's songs, set their similarity to a high value (e.g., 1.0)
    # so they appear prominently and serve as a reference point.
    # Use the cleaned artist name for indexing
    liked_artist_songs_indices = df_scaled[df_scaled['artists'] == liked_artist_name_cleaned].index
    plot_df.loc[liked_artist_songs_indices, 'similarity_to_liked_artist'] = 1.0

    # --- Matplotlib Configuration for Special Characters ---
    # Disable LaTeX interpretation for text to avoid errors with '$' and other special characters
    plt.rcParams['text.usetex'] = False
    # Corrected: Set preamble to an empty string, not an empty list
    plt.rcParams['text.latex.preamble'] = '' 

    # --- Tuning for RAM: Sample data for plotting ---
    # Define a sample size for the visualization to reduce memory usage.
    # Adjust this value based on your dataset size and available RAM.
    # For very large datasets, you might sample plot_df before PCA as well.
    sample_size_for_plot = 100 # Adjust this number as needed
    if len(plot_df) > sample_size_for_plot:
        # Prioritize keeping the liked artist's songs and top recommendations in the sample
        liked_songs_for_sample = plot_df[plot_df['Artist'] == liked_artist_name_cleaned]
        recommended_songs_for_sample = plot_df[plot_df['id'].isin(recommended_info['id'])]

        # Combine and remove duplicates, then sample the rest
        remaining_songs = plot_df[~plot_df['id'].isin(liked_songs_for_sample['id']) &
                                  ~plot_df['id'].isin(recommended_songs_for_sample['id'])]
        
        # Calculate how many more songs we need to sample
        num_needed = max(0, sample_size_for_plot - len(liked_songs_for_sample) - len(recommended_songs_for_sample))
        
        if num_needed > 0 and not remaining_songs.empty:
            sampled_remaining = remaining_songs.sample(n=min(num_needed, len(remaining_songs)), random_state=42)
            plot_df_sampled = pd.concat([liked_songs_for_sample, recommended_songs_for_sample, sampled_remaining]).drop_duplicates(subset=['id'])
        else:
            plot_df_sampled = pd.concat([liked_songs_for_sample, recommended_songs_for_sample]).drop_duplicates(subset=['id'])
        
        print(f"\nVisualizing a sample of {len(plot_df_sampled)} songs to conserve RAM.")
        plot_df_final = plot_df_sampled
    else:
        plot_df_final = plot_df
        print(f"\nVisualizing all {len(plot_df_final)} songs.")

    # --- Bubble Chart Visualization ---
    plt.figure(figsize=(16, 10))
    sns.set_style("whitegrid")
    sns.set_palette("tab20") # A diverse palette for multiple artists

    # Create the bubble chart using the sampled data
    bubble_chart = sns.scatterplot(
        x='PCA Component 1',
        y='PCA Component 2',
        hue='Artist', # Color by artist to show clustering
        size='similarity_to_liked_artist', # Size by similarity score (vector length interpretation)
        sizes=(100, 1000), # Range of bubble sizes
        data=plot_df_final, # Use the sampled/final DataFrame here
        legend='full',
        alpha=0.7, # Transparency for overlapping bubbles
        edgecolor='w', # White edge for better definition
        linewidth=1
    )

    plt.title(f'Song Clustering & Similarity to {liked_artist_name_cleaned} (Bubble Chart)', fontsize=18)
    plt.xlabel('PCA Component 1', fontsize=14)
    plt.ylabel('PCA Component 2', fontsize=14)

    # Annotate the liked artist's songs to make them stand out
    # Ensure annotations are only for songs present in the final plot_df
    liked_artist_songs_for_plot = plot_df_final[plot_df_final['Artist'] == liked_artist_name_cleaned]
    # Limit the number of annotations to prevent clutter
    max_annotations = 5 # Adjust as needed
    for i, row in liked_artist_songs_for_plot.head(max_annotations).iterrows():
        plt.text(row['PCA Component 1'] + 0.05, row['PCA Component 2'] + 0.05,
                 f"{row['Song Name']} ({row['Artist']})",
                 fontsize=9, color='darkred', weight='bold', ha='left', va='bottom')

    # Move legend outside to prevent overlap
    plt.legend(title='Artist', bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.show()

else:
    print("Could not generate recommendations or visualization.")

