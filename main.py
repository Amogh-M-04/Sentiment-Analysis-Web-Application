import pandas as pd
from transformers import pipeline
import streamlit as st
import altair as alt
import requests
from bs4 import BeautifulSoup
import io

def scrape_reviews(url):
    """Scrape reviews from product URL"""
    try:
        response = requests.get(url)
        soup = BeautifulSoup(response.text, 'html.parser')
        # This is a basic implementation - you'll need to customize the selectors
        # based on the specific website you're scraping from
        reviews = []
        # Example: Finding review elements (customize selectors as needed)
        review_elements = soup.find_all('div', class_='review-text')
        for element in review_elements:
            reviews.append(element.text.strip())
        return reviews
    except Exception as e:
        st.error(f"Error scraping reviews: {str(e)}")
        return []

def main():
    # Set page configuration
    st.set_page_config(
        page_title="Sentiment Analysis Dashboard",
        page_icon="💬",
        layout="wide",
    )
    
    # Sidebar content
    with st.sidebar:
        st.title("💡 About the App")
        st.info(
            """
            - This app analyzes the sentiment of your product reviews using a pre-trained NLP model.
            - Upload CSV file or enter product URL for analysis.
            - Sentiment categories include **Positive**, **Neutral**, and **Negative**.
            - Recommendations are provided based on the sentiment detected.
            """
        )
        st.markdown("---")
        st.write("👩‍💻 Created by **Amogh Matpathi**")
        st.write("🌐 [GitHub](https://github.com/your-profile111) | [Portfolio](https://your-portfolio.com1)")
    
    # Main Title
    st.title("📊 Sentiment Analysis Dashboard")
    
    # Input Method Selection
    input_method = st.radio(
        "Choose input method:",
        ["Upload CSV", "Enter Product URL", "Manual Entry"]
    )
    
    # Pre-trained model loading
    try:
        with st.spinner("Loading sentiment analysis model..."):
            sentiment_pipeline = pipeline("sentiment-analysis")
        st.success("Model loaded successfully!")
    except (TimeoutError, ConnectionError) as e:
        st.error(f"Error downloading the model: {e}")
        st.info("Please check your internet connection and try again.")
        st.stop()
    
    # Initialize reviews variable
    reviews = []
    
    if input_method == "Upload CSV":
        uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                # Check if the CSV has a 'review' or 'reviews' column
                review_column = next((col for col in df.columns if col.lower() in ['review', 'reviews', 'comment', 'comments']), None)
                if review_column:
                    reviews = df[review_column].dropna().tolist()
                    st.success(f"Successfully loaded {len(reviews)} reviews from CSV")
                else:
                    st.error("Could not find a review column in the CSV. Please ensure your CSV has a column named 'review' or 'reviews'")
            except Exception as e:
                st.error(f"Error reading CSV file: {str(e)}")
    
    elif input_method == "Enter Product URL":
        url = st.text_input("Enter product URL:")
        if url and st.button("Fetch Reviews"):
            with st.spinner("Fetching reviews from URL..."):
                reviews = scrape_reviews(url)
                if reviews:
                    st.success(f"Successfully scraped {len(reviews)} reviews")
                else:
                    st.warning("No reviews found at the given URL")
    
    else:  # Manual Entry
        user_reviews = st.text_area(
            "Write or paste customer reviews (one per line):",
            height=200,
            placeholder="E.g., 'This product is amazing!'",
        )
        if user_reviews.strip():
            reviews = user_reviews.strip().split("\n")
    
    # Analyze button
    if st.button("🔍 Analyze Sentiment") and reviews:
        # Process input and perform analysis
        df = pd.DataFrame({"Review": reviews})
        
        # Perform sentiment analysis
        with st.spinner("Analyzing sentiment..."):
            df['Sentiment'] = df['Review'].apply(
                lambda x: sentiment_pipeline(x)[0]['label'].capitalize()
            )
            df['Recommendations'] = df['Sentiment'].apply(generate_recommendations)
        
        # Display results
        st.markdown("## 📋 Sentiment Analysis Results")
        st.dataframe(df[['Review', 'Sentiment', 'Recommendations']])
        
        # Calculate sentiment counts and percentages
        sentiment_counts = df['Sentiment'].value_counts()
        total_reviews = len(df)
        sentiment_percentages = (sentiment_counts / total_reviews * 100).round(1)
        
        # Show summary metrics with visualizations
        st.markdown("### 📊 Sentiment Summary")
        
        # Create two columns for charts
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### Bar Chart")
            chart_data = pd.DataFrame({
                'Sentiment': sentiment_counts.index,
                'Count': sentiment_counts.values
            })
            
            bar_chart = alt.Chart(chart_data).mark_bar().encode(
                x='Sentiment',
                y='Count',
                color=alt.Color('Sentiment', scale=alt.Scale(scheme='set2'))
            ).properties(
                width=400,
                height=300
            )
            st.altair_chart(bar_chart, use_container_width=True)
        
        with col2:
            st.markdown("#### Pie Chart")
            pie_data = pd.DataFrame({
                'Sentiment': sentiment_percentages.index,
                'Percentage': sentiment_percentages.values
            })
            
            pie_chart = alt.Chart(pie_data).mark_arc().encode(
                theta='Percentage',
                color=alt.Color('Sentiment', scale=alt.Scale(scheme='set2')),
                tooltip=['Sentiment', 'Percentage']
            ).properties(
                width=400,
                height=300
            )
            st.altair_chart(pie_chart, use_container_width=True)
        
        # Display percentage breakdown
        st.markdown("### 📈 Detailed Breakdown")
        cols = st.columns(len(sentiment_counts))
        
        for idx, (sentiment, percentage) in enumerate(sentiment_percentages.items()):
            emoji = "😊" if sentiment == "Positive" else "😐" if sentiment == "Neutral" else "😔"
            cols[idx].metric(
                f"{emoji} {sentiment}",
                f"{percentage}%",
                f"{sentiment_counts[sentiment]} reviews"
            )
        
        # Add download button for results
        csv = df.to_csv(index=False)
        st.download_button(
            label="Download Results as CSV",
            data=csv,
            file_name="sentiment_analysis_results.csv",
            mime="text/csv"
        )
    
    elif not reviews:
        st.warning("⚠️ Please provide reviews using one of the input methods above.")

def generate_recommendations(sentiment):
    if sentiment == 'Negative':
        return "🔴 Address specific issues raised by the customer."
    elif sentiment == 'Neutral':
        return "🟡 Gather more feedback to improve customer satisfaction."
    elif sentiment == 'Positive':
        return "🟢 Highlight these reviews in marketing campaigns."
    else:
        return "⚪ No specific action needed."

if __name__ == "__main__":
    main()