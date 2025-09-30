import pandas as pd
from google.colab import drive
import os

# 1. Mount your Google Drive
drive.mount('/content/drive')




# 2. Define the path to your CSV file on Google Drive
# Replace 'Your_Folder_Name' with the actual folder name if it's inside a folder
# Otherwise, if it's directly in 'My Drive', just use 'My Drive'
file_path = '/content/drive/My Drive/Spotify/songs_with_attributes_and_lyrics.csv'

# Define the target size in bytes (200 MB)
TARGET_SIZE_BYTES = 200 * 1024 * 1024 # 200 * 1MB

# Initialize an empty list to store chunks
chunks = []
current_size_bytes = 0

print(f"Attempting to read approximately {TARGET_SIZE_BYTES / (1024 * 1024):.0f} MB from the CSV file...")

try:
    # Read the CSV in chunks
    # You might need to adjust the 'chunksize' based on your memory and file structure
    # A larger chunksize means fewer reads but each read consumes more memory.
    # 100,000 rows is an arbitrary starting point, adjust as needed.
    for i, chunk in enumerate(pd.read_csv(file_path, chunksize=100000)):
        chunks.append(chunk)
        # Estimate the size of the current DataFrame chunk in memory
        # This is an approximation and might not be exact to the file size on disk
        current_size_bytes += chunk.memory_usage(deep=True).sum()

        print(f"Read chunk {i+1}. Current data size: {current_size_bytes / (1024 * 1024):.2f} MB")

        if current_size_bytes >= TARGET_SIZE_BYTES:
            print(f"Reached target size of approximately {TARGET_SIZE_BYTES / (1024 * 1024):.0f} MB.")
            break

    # Concatenate the collected chunks into a single DataFrame
    df = pd.concat(chunks, ignore_index=True)

    print("\nSuccessfully loaded partial data into DataFrame.")
    print("DataFrame head:")
    print(df.head())
    print(f"DataFrame shape: {df.shape}")
    print(f"Total data loaded (approximate memory usage): {df.memory_usage(deep=True).sum() / (1024 * 1024):.2f} MB")

except FileNotFoundError:
    print(f"Error: File not found at '{file_path}'. Please ensure the path is correct and your Drive is mounted.")
except Exception as e:
    print(f"An error occurred: {e}")
    
    
    
 import pandas as pd
import numpy as np # For NaN values

# --- Preprocessing for all NLP tasks ---
# Download necessary NLTK data (run once)
import nltk

# List of NLTK packages to download
# Note: 'punkt' is the standard tokenizer. There's no 'punkt_tab'.
# 'omw-1.4' is often needed by WordNetLemmatizer for broader coverage.
nltk_packages = ['punkt_tab', 'stopwords', 'wordnet', 'omw-1.4', 'vader_lexicon']

for package in nltk_packages:
    try:
        # For 'punkt', the resource path is 'tokenizers/punkt'
        if package == 'punkt_tab':
            nltk.data.find('tokenizers/punkt_tab')
        # For 'vader_lexicon', the resource path is 'sentiment/vader_lexicon'
        elif package == 'vader_lexicon':
            nltk.data.find('sentiment/vader_lexicon')
        # For 'stopwords', 'wordnet', 'omw-1.4', they are typically under 'corpora'
        else:
            nltk.data.find(f'corpora/{package}')
        print(f"NLTK package '{package}' already downloaded.")
    except LookupError:
        # If LookupError occurs, the resource is not found, so download it
        print(f"NLTK package '{package}' not found. Attempting to download...")
        try:
            nltk.download(package)
            print(f"Successfully downloaded NLTK package: {package}")
        except Exception as e:
            print(f"Error downloading NLTK package '{package}': {e}")
    except Exception as e:
        # Catch any other unexpected errors during the find process
        print(f"An unexpected error occurred while checking for NLTK package '{package}': {e}")


#Applying EDA and cleaning lyrics data of stopwords and lemmatization. 

import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# It's crucial that stopwords and wordnet are available after the downloads
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess_lyrics(text):
    if pd.isna(text):
        return ""
    text = str(text).lower() # Ensure it's a string and lowercase
    text = re.sub(r'[\n\r]+', ' ', text) # Remove newlines and carriage returns
    text = re.sub(r'[^a-z\s]', '', text) # Remove punctuation and numbers
    tokens = word_tokenize(text)
    # Filter out stop words and single-character tokens
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words and len(word) > 1]
    return ' '.join(tokens)

# Assuming 'df' is your DataFrame with a 'lyrics' column
df['processed_lyrics'] = df['lyrics'].apply(preprocess_lyrics)

print("DataFrame after preprocessing 'lyrics' column:")
print(df[['lyrics', 'processed_lyrics']].head())
print("-" * 50)


#Read updated sheet with processed lyrics data

import pandas as pd
import os
import numpy as np # For NaN values, if your df still contains them

# --- Assuming your DataFrame 'df' is already loaded and processed ---
# This script expects 'df' to be defined before this point.

# --- Define the original file path and new file name ---
# IMPORTANT: You need to replace 'your_original_file_path.csv' with the actual
# path to your *input* CSV file on Google Drive.
# For example: '/content/drive/MyDrive/Your_Folder/original_data.csv'
# This path is used to determine the output directory.

# Placeholder for your original file path.
# Adjust this to reflect where your original CSV file is located on Google Drive.
# Example if your original file was 'my_data.csv' in 'My_NLP_Project' folder on MyDrive:
original_file_path = '/content/drive/My Drive/Spotify/songs_with_attributes_and_lyrics.csv'

# Extract the directory from the original file path
output_directory = os.path.dirname(original_file_path)

# Define the new file name for the processed data
new_file_name = 'songs_wit_processed_lyrics_data.csv' # You can change this name

# Construct the full path for the new CSV file
new_file_path = os.path.join(output_directory, new_file_name)

# --- Save the DataFrame to CSV ---
# index=False prevents pandas from writing the DataFrame index as a column in the CSV
try:
    df.to_csv(new_file_path, index=False)
    print(f"\nDataFrame successfully saved to: {new_file_path}")
except NameError:
    print("\nError: DataFrame 'df' is not defined. Please ensure your DataFrame is loaded or created before running this code.")
except Exception as e:
    print(f"\nError saving DataFrame to CSV: {e}")
    print("Please ensure Google Drive is mounted (e.g., in Google Colab: 'from google.colab import drive; drive.mount('/content/drive')')")
    print("Also, verify the 'original_file_path' variable points to a valid directory on your Drive.")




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

# WORD CLOUD

import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud, STOPWORDS # Import WordCloud library
import nltk # For NLTK data downloads
import re # For text cleaning if using raw lyrics
from nltk.corpus import stopwords # For text cleaning if using raw lyrics
from nltk.stem import WordNetLemmatizer # For text cleaning if using raw lyrics
from nltk.tokenize import word_tokenize # For text cleaning if using raw lyrics

# --- NLTK Data Downloads (Ensure necessary resources are available) ---
# This block ensures that 'punkt' and 'stopwords' are downloaded for word cloud
# and general text processing if you decide to use raw lyrics or other text.
nltk_packages = ['punkt', 'stopwords']
for package in nltk_packages:
    try:
        if package == 'punkt':
            nltk.data.find('tokenizers/punkt')
        elif package == 'stopwords':
            nltk.data.find('corpora/stopwords')
        print(f"NLTK package '{package}' already downloaded.")
    except LookupError:
        print(f"NLTK package '{package}' not found. Attempting download...")
        try:
            nltk.download(package)
            print(f"Successfully downloaded NLTK package: {package}")
        except Exception as e:
            print(f"Error downloading NLTK package '{package}': {e}")

# Initialize NLTK components if you need to process raw lyrics here
# stop_words = set(stopwords.words('english'))
# lemmatizer = WordNetLemmatizer()

# --- Word Cloud Generation ---
# This code assumes 'df' is your pandas DataFrame and it has a 'processed_lyrics' column.
# If you want to use the raw 'lyrics' column, ensure it's clean or apply preprocessing here.

if 'df' in locals() and not df.empty and 'processed_lyrics' in df.columns:
    print("\n--- Generating Word Cloud for Lyrics ---")

    # Combine all processed lyrics into a single string
    # Fill NaN values with an empty string to avoid errors during concatenation
    all_lyrics_text = " ".join(df['processed_lyrics'].fillna('').astype(str))

    if not all_lyrics_text.strip():
        print("No valid text found in 'processed_lyrics' column to generate word cloud.")
    else:
        # Define custom stopwords if needed, or use NLTK's default
        # For word cloud, it's often good to remove very common words that don't add much meaning.
        # You can add more words to this set.
        custom_stopwords = set(STOPWORDS)
        custom_stopwords.update(["verse", "chorus", "bridge", "intro", "outro", "oh", "yeah", "like", "just", "get", "dont", "gonna", "got", "know", "want", "can", "come", "go", "out", "back", "one", "time", "feel", "make", "take", "see", "say", "baby", "love", "nigga", "fuck", "shit"]) # Example additions

        # Create a WordCloud object
        wordcloud = WordCloud(
            width=1000, # Width of the word cloud image
            height=600, # Height of the word cloud image
            background_color='white', # Background color
            colormap='viridis', # Colormap for words (e.g., 'viridis', 'plasma', 'magma')
            stopwords=custom_stopwords, # Set of stopwords to exclude
            min_font_size=10, # Minimum font size for words
            max_words=200 # Maximum number of words to display
        ).generate(all_lyrics_text)

        # Display the generated image:
        plt.figure(figsize=(10, 7)) # Adjust figure size for better display
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off') # Do not show axes
        plt.title('Most Frequent Words in Lyrics', fontsize=16)
        plt.show()

        print("Word cloud displayed.")
        print("-" * 50)
else:
    print("\nDataFrame 'df' is not loaded, is empty, or 'processed_lyrics' column is missing.")
    print("Please ensure your DataFrame 'df' is loaded and has a 'processed_lyrics' column before generating the word cloud.")




# Repeating words of over 4 character length

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
import re
from collections import Counter
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download once
nltk.download('punkt')
nltk.download('stopwords')


# Combine all lyrics
all_text = " ".join(df['lyrics'].dropna()).lower()
all_text = re.sub(r'[^a-z\s]', '', all_text)

# Tokenize
tokens = word_tokenize(all_text)

# Remove stopwords and short words
stop_words = set(stopwords.words('english'))
tokens = [t for t in tokens if t not in stop_words and len(t) > 4]

# Count word frequencies
word_freq = Counter(tokens)
common_words = word_freq.most_common(10)

# Separate words and counts
words, counts = zip(*common_words)

# Plot
plt.figure(figsize=(8, 5))
sns.barplot(x=list(counts), y=list(words), palette='viridis')
plt.title("Top 10 Most Frequent Words (> 4 letters)")
plt.xlabel("Count")
plt.ylabel("Word")
plt.show()






#Sentiment Analysis

import pandas as pd
import nltk
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import numpy as np # For NaN values

# --- Initialize NLTK components and ensure downloads ---
# This section ensures that all necessary NLTK data for preprocessing
# and sentiment analysis is available.

# Ensure stopwords is downloaded before initializing stop_words
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    print("stopwords not found. Attempting download...")
    try:
        nltk.download('stopwords')
        print("stopwords successfully downloaded.")
    except Exception as e:
        print(f"Error downloading stopwords: {e}")

# Initialize stop_words and lemmatizer (assuming these are used elsewhere or for context)
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# Ensure vader_lexicon is downloaded right before initializing SentimentIntensityAnalyzer
try:
    nltk.data.find('sentiment/vader_lexicon')
except LookupError:
    print("vader_lexicon not found. Attempting download...")
    try:
        nltk.download('vader_lexicon')
        print("vader_lexicon successfully downloaded for sentiment analysis.")
    except Exception as e:
        print(f"Error downloading vader_lexicon for sentiment analysis: {e}")

# Initialize VADER sentiment analyzer
analyzer = SentimentIntensityAnalyzer()


# --- Sentiment Analysis Function ---
def get_sentiment(text):
    """
    Analyzes the sentiment of a given text using VADER.
    Returns a dictionary with 'neg', 'neu', 'pos', 'compound' scores
    and a 'sentiment_label' ('Positive', 'Negative', 'Neutral').
    Handles NaN or empty input text by returning neutral scores.
    """
    if pd.isna(text) or not text.strip():
        return {'neg': 0.0, 'neu': 0.0, 'pos': 0.0, 'compound': 0.0, 'sentiment_label': 'Neutral'}

    # Get polarity scores from VADER
    vs = analyzer.polarity_scores(text)

    # Assign a sentiment label based on the compound score
    if vs['compound'] >= 0.05:
        vs['sentiment_label'] = 'Positive'
    elif vs['compound'] <= -0.05:
        vs['sentiment_label'] = 'Negative'
    else:
        vs['sentiment_label'] = 'Neutral'
    return vs


# --- Apply Sentiment Analysis to DataFrame ---
# This code assumes 'df' is your pandas DataFrame and it has a 'lyrics' column.
# If 'df' is not yet defined, you will get a NameError.
# Ensure 'df' is loaded before this step.

if 'df' in locals() and not df.empty:
    print("\nApplying sentiment analysis to the 'lyrics' column...")
    df['sentiment'] = df['lyrics'].apply(get_sentiment)

    # Extract individual sentiment scores and label into separate columns for easier access
    df['sentiment_neg'] = df['sentiment'].apply(lambda x: x['neg'])
    df['sentiment_neu'] = df['sentiment'].apply(lambda x: x['neu'])
    df['sentiment_pos'] = df['sentiment'].apply(lambda x: x['pos'])
    df['sentiment_compound'] = df['sentiment'].apply(lambda x: x['compound'])
    df['sentiment_label'] = df['sentiment'].apply(lambda x: x['sentiment_label'])

    print("Sentiment analysis complete.")
    print("\n--- Lyrical Sentiment Analysis Results (Top 5 Rows) ---")
    print("DataFrame with sentiment scores and labels:")
    print(df[['lyrics', 'sentiment_compound', 'sentiment_label']].head())
    print("-" * 50)
else:
    print("\nDataFrame 'df' is not loaded or is empty. Cannot perform sentiment analysis.")
    print("Please ensure your DataFrame 'df' is loaded with a 'lyrics' column before running this code.")




#Sentiment Graph

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd # Import pandas in case df is not globally available in the execution environment

# This code assumes 'df' is your pandas DataFrame and it already has a 'sentiment_label' column.
# If 'df' is not defined or the 'sentiment_label' column is missing,
# you will get an error or a message indicating the issue.

if 'df' in locals() and not df.empty and 'sentiment_label' in df.columns:
    print("\n--- Generating Sentiment Distribution Chart ---")

    # Set the style for better aesthetics
    sns.set_style("whitegrid")

    plt.figure(figsize=(8, 6)) # Adjust figure size as needed
    # Create a countplot to visualize the distribution of sentiment labels
    # 'order' ensures the bars are displayed in a consistent sequence
    sns.countplot(x='sentiment_label', data=df, palette='viridis', order=['Positive', 'Neutral', 'Negative'])

    plt.title('Overall Sentiment Distribution of Lyrics', fontsize=16)
    plt.xlabel('Sentiment Category', fontsize=12)
    plt.ylabel('Number of Lyrics', fontsize=12)
    plt.xticks(fontsize=10) # Adjust x-axis tick font size
    plt.yticks(fontsize=10) # Adjust y-axis tick font size
    plt.grid(axis='y', linestyle='--', alpha=0.7) # Add a subtle grid for readability

    # Add value labels on top of the bars for better readability
    for p in plt.gca().patches:
        plt.gca().annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width() / 2., p.get_height()),
                           ha='center', va='center', xytext=(0, 5), textcoords='offset points', fontsize=10)

    plt.tight_layout() # Adjust layout to prevent labels from overlapping
    plt.show() # Display the plot

    print("Sentiment distribution chart displayed.")
    print("-" * 50)
else:
    print("\nDataFrame 'df' is not loaded, is empty, or 'sentiment_label' column is missing.")
    print("Please ensure your DataFrame 'df' is loaded and sentiment analysis has been performed (i.e., 'sentiment_label' column exists) before running this code.")




#Install Punkit_tab

import nltk
nltk.download('punkt_tab')

# Check if 'punkt' tokenizer is available
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    print("NLTK 'punkt' tokenizer not found. Attempting download...")
    nltk.download('punkt')



# Type-Token Ratio (TTR) and Flesch-Kincaid Grade Level

!pip install textstat -qqq

import pandas as pd
import numpy as np
import nltk
from nltk.tokenize import word_tokenize
import textstat

# --- Ensure NLTK 'punkt' tokenizer is available for word_tokenize ---
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    print("NLTK 'punkt' tokenizer not found. Attempting download...")
    nltk.download('punkt')
    print("NLTK 'punkt' tokenizer successfully downloaded.")

# Function to calculate Type-Token Ratio (TTR)
def calculate_ttr(text):
    if pd.isna(text) or not text.strip():
        return 0.0
    tokens = word_tokenize(text.lower())
    if not tokens:
        return 0.0
    return len(set(tokens)) / len(tokens)

# Function to calculate Readability (Flesch-Kincaid Grade Level)
def calculate_readability(text):
    if pd.isna(text) or not text.strip():
        return np.nan
    try:
        return textstat.flesch_kincaid_grade(text)
    except Exception as e:
        print(f"Warning: Could not calculate readability for text: '{text[:50]}...' Error: {e}")
        return np.nan

# --- Example DataFrame ---

if 'df' in locals() and not df.empty and 'lyrics' in df.columns:
    print("\nCalculating Type-Token Ratio (TTR) and Flesch-Kincaid Grade Level...")
    df['ttr'] = df['lyrics'].apply(calculate_ttr)
    df['flesch_kincaid_grade'] = df['lyrics'].apply(calculate_readability)

    print("Lyrical complexity analysis complete.")
    print("\n--- Results (Top 5 Rows) ---")
    print(df[['lyrics', 'ttr', 'flesch_kincaid_grade']].head())
else:
    print("\nDataFrame 'df' is not loaded, is empty, or 'lyrics' column is missing.")



# Type-Token Ratio (TTR) and Flesch-Kincaid Grade Level  -- VISUALIZATION


import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd # Ensure pandas is imported for DataFrame operations
import numpy as np # Ensure numpy is imported for numerical operations

# This code assumes 'df' is your pandas DataFrame and it already has
# 'ttr' and 'flesch_kincaid_grade' columns.
# If 'df' is not defined or the required columns are missing,
# you will get an error or a message indicating the issue.

if 'df' in locals() and not df.empty and 'ttr' in df.columns and 'flesch_kincaid_grade' in df.columns:
    print("\n--- Generating Lyrical Complexity Visualization ---")

    # Drop rows with NaN values in 'ttr' or 'flesch_kincaid_grade' to avoid plotting issues
    df_plot = df.dropna(subset=['ttr', 'flesch_kincaid_grade']).copy()

    if df_plot.empty:
        print("No valid data points for TTR and Flesch-Kincaid Grade after dropping NaNs. Cannot generate plot.")
    else:
        # Set the style for better aesthetics
        sns.set_style("whitegrid")

        # --- Option 1: Joint Plot with Kernel Density Estimate (KDE) ---
        # This shows the scatter plot, along with density estimates on the margins.
        # It's good for visualizing the distribution and relationship of two continuous variables.
        g = sns.jointplot(
            x='ttr',
            y='flesch_kincaid_grade',
            data=df_plot,
            kind='kde', # Use Kernel Density Estimate for a smooth, colorful representation
            cmap='viridis', # Choose a colorful colormap
            fill=True, # Fill the density contours
            height=8, # Size of the plot
            space=0.1, # Space between the joint plot and the marginal plots
            joint_kws={'alpha': 0.7}, # Transparency for the main plot
            marginal_kws={'color': 'purple'} # Color for marginal distributions
        )

        g.set_axis_labels('Type-Token Ratio (TTR)', 'Flesch-Kincaid Grade Level', fontsize=12)
        g.fig.suptitle('Lyrical Complexity: TTR vs. Flesch-Kincaid Grade (KDE)', y=1.02, fontsize=16) # Adjust title position
        plt.show()

        # --- Option 2: Joint Plot with Hexbin (alternative to KDE) ---
        # This creates a hexagonal binning of the data, useful for very dense scatter plots.
        # Uncomment the following block if you prefer this visualization.
        # print("\n--- Generating Lyrical Complexity Hexbin Plot ---")
        # g_hex = sns.jointplot(
        #     x='ttr',
        #     y='flesch_kincaid_grade',
        #     data=df_plot,
        #     kind='hex', # Use hexagonal binning
        #     cmap='magma', # Another colorful colormap
        #     height=8,
        #     space=0.1,
        #     joint_kws={'gridsize': 30}, # Number of hexagonal bins
        #     marginal_kws={'color': 'orange'}
        # )
        # g_hex.set_axis_labels('Type-Token Ratio (TTR)', 'Flesch-Kincaid Grade Level', fontsize=12)
        # g_hex.fig.suptitle('Lyrical Complexity: TTR vs. Flesch-Kincaid Grade (Hexbin)', y=1.02, fontsize=16)
        # plt.show()


        print("Lyrical complexity visualization displayed.")
        print("-" * 50)
else:
    print("\nDataFrame 'df' is not loaded, is empty, or 'ttr'/'flesch_kincaid_grade' columns are missing.")
    print("Please ensure your DataFrame 'df' is loaded and lyrical complexity analysis has been performed before running this code.")

