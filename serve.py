import pandas as pd
from textblob import TextBlob
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import json
import re  # Import the re module for regular expressions

# Step 1: Load the Data
# Assuming your data is in a JSON file (e.g., 'reviews.json')
data = []
with open('review.jsonl', 'r') as file:
    for line in file:
        data.append(json.loads(line))

# Convert the data into a DataFrame
df = pd.DataFrame(data)

# Step 2: Preprocess the Data
# Clean the review text
def clean_text(text):
    text = re.sub(r'\W', ' ', text)  # Remove special characters
    text = re.sub(r'\s+', ' ', text)  # Remove extra spaces
    return text.strip()

df['text'] = df['text'].apply(clean_text)

# Step 3: Perform Sentiment Analysis
# Calculate sentiment polarity for each review
df['sentiment'] = df['text'].apply(lambda x: TextBlob(x).sentiment.polarity)

# Step 4: Identify Anomalies
# Flag reviews where sentiment and rating do not match
df['anomaly'] = ((df['sentiment'] > 0.5) & (df['rating'] < 3)) | ((df['sentiment'] < -0.5) & (df['rating'] > 3))

# Print anomalies
print("Anomalies detected:")
print(df[df['anomaly']][['text', 'rating', 'sentiment']])

# Calculate review length (number of words)
df['review_length'] = df['text'].apply(lambda x: len(x.split()))

from wordcloud import WordCloud  # Ensure WordCloud is imported

# Function to generate word clouds
def generate_wordcloud(text, title):
    # Create a WordCloud object
    wc = WordCloud(width=800, height=400, background_color='white').generate(text)
    
    # Plot the word cloud
    plt.figure(figsize=(10, 5))
    plt.imshow(wc, interpolation='bilinear')
    plt.title(title)
    plt.axis('off')
    plt.show()

# Word Cloud for Fake Reviews
fake_reviews_text = ' '.join(df[df['anomaly']]['text'])
generate_wordcloud(fake_reviews_text, 'Word Cloud for Fake Reviews')

# Word Cloud for Genuine Reviews
genuine_reviews_text = ' '.join(df[~df['anomaly']]['text'])
generate_wordcloud(genuine_reviews_text, 'Word Cloud for Genuine Reviews')

# Step 5: Perform Regression Analysis
# Prepare features and target
# For simplicity, let's assume 'price' is a column in the dataset
# If not, you can add a dummy price column for demonstration
df['price'] = df['rating'].apply(lambda x: 10.0 if x > 3 else 5.0)  
# Features: anomaly flag and sentiment score
X = df[['anomaly', 'sentiment']]
# Target: price
y = df['price']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train a linear regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
print(f'Mean Squared Error (MSE): {mean_squared_error(y_test, y_pred)}')
print(f'R-squared (R2): {r2_score(y_test, y_pred)}')

# Step 6: Visualize Results
# Plot anomalies
plt.figure(figsize=(10, 6))
sns.scatterplot(x=df['sentiment'], y=df['rating'], hue=df['anomaly'])
plt.title('Sentiment vs Rating with Anomalies')
plt.show()

# Plot regression results
plt.figure(figsize=(10, 6))
sns.regplot(x=y_test, y=y_pred)
plt.title('Actual vs Predicted Price')
plt.xlabel('Actual Price')
plt.ylabel('Predicted Price')
plt.show()

# Step 7: Visualize Fake Reviews vs Sentiment Score
plt.figure(figsize=(10, 6))

# Create a scatter plot for fake vs genuine reviews
sns.scatterplot(x=df['sentiment'], y=df['anomaly'], hue=df['anomaly'], palette={True: 'red', False: 'blue'})
plt.title('Fake Reviews vs Sentiment Score')
plt.xlabel('Sentiment Score')
plt.ylabel('Fake Review (Anomaly)')
plt.yticks([0, 1], ['Genuine', 'Fake'])  # Label y-axis
plt.show()

# Alternatively, use a box plot to compare sentiment scores for fake vs genuine reviews
plt.figure(figsize=(10, 6))
sns.boxplot(x=df['anomaly'], y=df['sentiment'], palette={True: 'red', False: 'blue'})
plt.title('Sentiment Score Distribution: Fake vs Genuine Reviews')
plt.xlabel('Fake Review (Anomaly)')
plt.ylabel('Sentiment Score')
plt.xticks([0, 1], ['Genuine', 'Fake'])  # Label x-axis
plt.show()

# Step 8: Visualize Fake Reviews vs Review Length
plt.figure(figsize=(10, 6))

# Box plot to compare review length for fake vs genuine reviews
sns.boxplot(x=df['anomaly'], y=df['review_length'], palette={True: 'red', False: 'blue'})
plt.title('Review Length Distribution: Fake vs Genuine Reviews')
plt.xlabel('Fake Review (Anomaly)')
plt.ylabel('Review Length (Number of Words)')
plt.xticks([0, 1], ['Genuine', 'Fake'])  # Label x-axis
plt.show()

# Histogram to show review length distribution for fake and genuine reviews
plt.figure(figsize=(10, 6))
sns.histplot(data=df, x='review_length', hue='anomaly', kde=True, palette={True: 'red', False: 'blue'})
plt.title('Review Length Distribution: Fake vs Genuine Reviews')
plt.xlabel('Review Length (Number of Words)')
plt.ylabel('Frequency')
plt.legend(title='Fake Review', labels=['Genuine', 'Fake'])
plt.show()