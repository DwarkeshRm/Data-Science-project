import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
import warnings

warnings.filterwarnings('ignore')

nltk.download('vader_lexicon', quiet=True)

st.set_page_config(page_title="Amazon Reviews Sentiment Analysis", layout="wide", page_icon="📊")


@st.cache_data
def load_data():
    df = pd.read_csv('amazon_reviews.csv')
    return df


@st.cache_resource
def get_sentiment_analyzer():
    return SentimentIntensityAnalyzer()


def analyze_sentiment(text, sia):
    scores = sia.polarity_scores(text)
    compound_score = scores['compound']

    if compound_score >= 0.05:
        return 'Positive', compound_score
    elif compound_score <= -0.05:
        return 'Negative', compound_score
    else:
        return 'Neutral', compound_score


def create_wordcloud(text, colormap='viridis'):
    wordcloud = WordCloud(width=800, height=400,
                          background_color='white',
                          colormap=colormap,
                          max_words=100).generate(text)
    return wordcloud


st.title("📊 Amazon Customer Reviews - Sentiment Analysis")
st.markdown("### Analyzing customer sentiment to understand product feedback")
st.markdown("---")

df = load_data()
sia = get_sentiment_analyzer()

with st.spinner('Analyzing sentiments...'):
    df['sentiment'], df['sentiment_score'] = zip(*df['review_text'].apply(lambda x: analyze_sentiment(x, sia)))

sentiment_counts = df['sentiment'].value_counts()
positive_count = sentiment_counts.get('Positive', 0)
neutral_count = sentiment_counts.get('Neutral', 0)
negative_count = sentiment_counts.get('Negative', 0)
total_reviews = len(df)

st.subheader("📈 Sentiment Overview")
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(label="Total Reviews", value=total_reviews)
with col2:
    st.metric(label="😊 Positive", value=positive_count, delta=f"{(positive_count / total_reviews * 100):.1f}%")
with col3:
    st.metric(label="😐 Neutral", value=neutral_count, delta=f"{(neutral_count / total_reviews * 100):.1f}%")
with col4:
    st.metric(label="😞 Negative", value=negative_count, delta=f"{(negative_count / total_reviews * 100):.1f}%")

st.markdown("---")

st.subheader("🏷️ Category Analysis")
st.markdown("Filter and compare sentiment across different product categories")

categories = ['All Categories'] + sorted(df['category'].unique().tolist())
selected_category = st.selectbox("Select Product Category:", categories, key='category_filter')

if selected_category == 'All Categories':
    filtered_by_category = df
else:
    filtered_by_category = df[df['category'] == selected_category]

col_cat1, col_cat2, col_cat3, col_cat4 = st.columns(4)

with col_cat1:
    st.metric(label="Reviews in Category", value=len(filtered_by_category))
with col_cat2:
    cat_positive = len(filtered_by_category[filtered_by_category['sentiment'] == 'Positive'])
    st.metric(label="😊 Positive", value=cat_positive)
with col_cat3:
    cat_neutral = len(filtered_by_category[filtered_by_category['sentiment'] == 'Neutral'])
    st.metric(label="😐 Neutral", value=cat_neutral)
with col_cat4:
    cat_negative = len(filtered_by_category[filtered_by_category['sentiment'] == 'Negative'])
    st.metric(label="😞 Negative", value=cat_negative)

col_cat_viz1, col_cat_viz2 = st.columns(2)

with col_cat_viz1:
    st.markdown("#### Sentiment by Category Comparison")

    category_sentiment = df.groupby(['category', 'sentiment']).size().reset_index(name='count')

    fig_cat_sentiment = px.bar(
        category_sentiment,
        x='category',
        y='count',
        color='sentiment',
        color_discrete_map={'Positive': '#2ecc71', 'Neutral': '#f39c12', 'Negative': '#e74c3c'},
        barmode='group',
        labels={'category': 'Product Category', 'count': 'Number of Reviews'},
        title='Sentiment Distribution Across Categories'
    )

    fig_cat_sentiment.update_layout(
        xaxis_tickangle=-45,
        height=400,
        template="plotly_white",
        legend_title="Sentiment"
    )

    st.plotly_chart(fig_cat_sentiment, use_container_width=True)

with col_cat_viz2:
    st.markdown("#### Average Sentiment Score by Category")

    category_avg = df.groupby('category')['sentiment_score'].mean().reset_index()
    category_avg = category_avg.sort_values('sentiment_score', ascending=False)

    fig_cat_avg = px.bar(
        category_avg,
        x='category',
        y='sentiment_score',
        color='sentiment_score',
        color_continuous_scale=['#e74c3c', '#f39c12', '#2ecc71'],
        labels={'category': 'Product Category', 'sentiment_score': 'Avg Sentiment Score'},
        title='Average Sentiment Score by Category'
    )

    fig_cat_avg.update_layout(
        xaxis_tickangle=-45,
        height=400,
        template="plotly_white",
        showlegend=False
    )

    st.plotly_chart(fig_cat_avg, use_container_width=True)

st.markdown("---")

st.subheader("📊 Visualizations")
st.markdown(f"**Showing data for: {selected_category}**")

sentiment_counts_filtered = filtered_by_category['sentiment'].value_counts()
positive_count_filtered = sentiment_counts_filtered.get('Positive', 0)
neutral_count_filtered = sentiment_counts_filtered.get('Neutral', 0)
negative_count_filtered = sentiment_counts_filtered.get('Negative', 0)

tab1, tab2, tab3 = st.tabs(["Bar Chart", "Pie Chart", "Word Clouds"])

with tab1:
    st.markdown("#### Sentiment Distribution - Bar Chart")

    fig_bar = go.Figure(data=[
        go.Bar(
            x=['Positive', 'Neutral', 'Negative'],
            y=[positive_count_filtered, neutral_count_filtered, negative_count_filtered],
            marker_color=['#2ecc71', '#f39c12', '#e74c3c'],
            text=[positive_count_filtered, neutral_count_filtered, negative_count_filtered],
            textposition='auto',
        )
    ])

    fig_bar.update_layout(
        title="Number of Reviews by Sentiment Category",
        xaxis_title="Sentiment",
        yaxis_title="Number of Reviews",
        height=500,
        showlegend=False,
        template="plotly_white"
    )

    st.plotly_chart(fig_bar, use_container_width=True)

with tab2:
    st.markdown("#### Sentiment Distribution - Pie Chart")

    fig_pie = go.Figure(data=[
        go.Pie(
            labels=['Positive', 'Neutral', 'Negative'],
            values=[positive_count_filtered, neutral_count_filtered, negative_count_filtered],
            marker_colors=['#2ecc71', '#f39c12', '#e74c3c'],
            hole=0.3,
            textinfo='label+percent+value',
        )
    ])

    fig_pie.update_layout(
        title="Sentiment Proportion",
        height=500,
        template="plotly_white"
    )

    st.plotly_chart(fig_pie, use_container_width=True)

with tab3:
    st.markdown("#### Word Clouds by Sentiment")

    col_wc1, col_wc2, col_wc3 = st.columns(3)

    with col_wc1:
        st.markdown("**Positive Reviews**")
        positive_reviews_text = ' '.join(
            filtered_by_category[filtered_by_category['sentiment'] == 'Positive']['review_text'].tolist())
        if positive_reviews_text.strip():
            wc_positive = create_wordcloud(positive_reviews_text, 'Greens')
            fig_wc_pos, ax_wc_pos = plt.subplots(figsize=(8, 6))
            ax_wc_pos.imshow(wc_positive, interpolation='bilinear')
            ax_wc_pos.axis('off')
            ax_wc_pos.set_title('Positive Sentiment', fontsize=14, fontweight='bold')
            st.pyplot(fig_wc_pos)
        else:
            st.info("No positive reviews available")

    with col_wc2:
        st.markdown("**Neutral Reviews**")
        neutral_reviews_text = ' '.join(
            filtered_by_category[filtered_by_category['sentiment'] == 'Neutral']['review_text'].tolist())
        if neutral_reviews_text.strip():
            wc_neutral = create_wordcloud(neutral_reviews_text, 'YlOrBr')
            fig_wc_neu, ax_wc_neu = plt.subplots(figsize=(8, 6))
            ax_wc_neu.imshow(wc_neutral, interpolation='bilinear')
            ax_wc_neu.axis('off')
            ax_wc_neu.set_title('Neutral Sentiment', fontsize=14, fontweight='bold')
            st.pyplot(fig_wc_neu)
        else:
            st.info("No neutral reviews available")

    with col_wc3:
        st.markdown("**Negative Reviews**")
        negative_reviews_text = ' '.join(
            filtered_by_category[filtered_by_category['sentiment'] == 'Negative']['review_text'].tolist())
        if negative_reviews_text.strip():
            wc_negative = create_wordcloud(negative_reviews_text, 'Reds')
            fig_wc_neg, ax_wc_neg = plt.subplots(figsize=(8, 6))
            ax_wc_neg.imshow(wc_negative, interpolation='bilinear')
            ax_wc_neg.axis('off')
            ax_wc_neg.set_title('Negative Sentiment', fontsize=14, fontweight='bold')
            st.pyplot(fig_wc_neg)
        else:
            st.info("No negative reviews available")

st.markdown("---")

st.subheader("🔍 Detailed Review Analysis")

filter_option = st.selectbox("Filter by Sentiment:", ["All", "Positive", "Neutral", "Negative"])

if filter_option == "All":
    filtered_df = filtered_by_category
else:
    filtered_df = filtered_by_category[filtered_by_category['sentiment'] == filter_option]

st.markdown(f"**Showing {len(filtered_df)} reviews**")

display_df = filtered_df[['product_name', 'review_text', 'rating', 'sentiment', 'sentiment_score']].copy()
display_df['sentiment_score'] = display_df['sentiment_score'].round(3)

st.dataframe(
    display_df,
    use_container_width=True,
    hide_index=True,
    column_config={
        "product_name": st.column_config.TextColumn("Product", width="medium"),
        "review_text": st.column_config.TextColumn("Review", width="large"),
        "rating": st.column_config.NumberColumn("Rating", format="%d ⭐"),
        "sentiment": st.column_config.TextColumn("Sentiment", width="small"),
        "sentiment_score": st.column_config.NumberColumn("Score", format="%.3f"),
    }
)

st.markdown("---")

st.subheader("📌 Additional Insights")

col_insight1, col_insight2 = st.columns(2)

with col_insight1:
    st.markdown("#### Average Rating by Sentiment")
    avg_rating = filtered_by_category.groupby('sentiment')['rating'].mean().round(2)

    fig_avg = go.Figure(data=[
        go.Bar(
            x=avg_rating.index,
            y=avg_rating.values,
            marker_color=['#2ecc71', '#e74c3c', '#f39c12'],
            text=avg_rating.values,
            textposition='auto',
        )
    ])

    fig_avg.update_layout(
        xaxis_title="Sentiment",
        yaxis_title="Average Rating",
        height=400,
        showlegend=False,
        template="plotly_white"
    )

    st.plotly_chart(fig_avg, use_container_width=True)

with col_insight2:
    st.markdown("#### Sentiment Score Distribution")

    fig_dist = px.histogram(
        filtered_by_category,
        x='sentiment_score',
        color='sentiment',
        nbins=30,
        color_discrete_map={'Positive': '#2ecc71', 'Neutral': '#f39c12', 'Negative': '#e74c3c'},
        labels={'sentiment_score': 'Sentiment Score', 'count': 'Frequency'},
        title='Distribution of Sentiment Scores'
    )

    fig_dist.update_layout(
        height=400,
        template="plotly_white"
    )

    st.plotly_chart(fig_dist, use_container_width=True)

st.markdown("---")

st.subheader("📈 Time-Series Analysis: Sentiment Trends Over Time")
st.markdown("Track how customer sentiment changes over time with interactive visualizations")

df['review_date'] = pd.to_datetime(df['review_date'])
df_sorted = df.sort_values('review_date')

col_time1, col_time2 = st.columns([2, 1])

with col_time1:
    st.markdown("#### Sentiment Trends Over Time")

    daily_sentiment = df_sorted.groupby([pd.Grouper(key='review_date', freq='W'), 'sentiment']).size().reset_index(
        name='count')

    fig_timeline = px.line(
        daily_sentiment,
        x='review_date',
        y='count',
        color='sentiment',
        color_discrete_map={'Positive': '#2ecc71', 'Neutral': '#f39c12', 'Negative': '#e74c3c'},
        labels={'review_date': 'Review Date', 'count': 'Number of Reviews'},
        title='Weekly Sentiment Trends',
        markers=True
    )

    fig_timeline.update_layout(
        height=400,
        template="plotly_white",
        hovermode='x unified',
        legend_title="Sentiment"
    )

    st.plotly_chart(fig_timeline, use_container_width=True)

with col_time2:
    st.markdown("#### Monthly Sentiment Summary")

    df_sorted['month'] = df_sorted['review_date'].dt.to_period('M').astype(str)
    monthly_avg = df_sorted.groupby('month')['sentiment_score'].mean().reset_index()

    fig_monthly = go.Figure(data=[
        go.Bar(
            x=monthly_avg['month'],
            y=monthly_avg['sentiment_score'],
            marker_color=['#2ecc71' if score > 0.05 else '#e74c3c' if score < -0.05 else '#f39c12'
                          for score in monthly_avg['sentiment_score']],
            text=monthly_avg['sentiment_score'].round(2),
            textposition='auto',
        )
    ])

    fig_monthly.update_layout(
        xaxis_title="Month",
        yaxis_title="Avg Sentiment Score",
        height=400,
        template="plotly_white",
        showlegend=False
    )

    st.plotly_chart(fig_monthly, use_container_width=True)

st.markdown("#### Sentiment Distribution by Month")

monthly_sentiment_dist = df_sorted.groupby(['month', 'sentiment']).size().unstack(fill_value=0)
monthly_sentiment_pct = monthly_sentiment_dist.div(monthly_sentiment_dist.sum(axis=1), axis=0) * 100

fig_monthly_stacked = go.Figure()

for sentiment in ['Positive', 'Neutral', 'Negative']:
    if sentiment in monthly_sentiment_pct.columns:
        color = {'Positive': '#2ecc71', 'Neutral': '#f39c12', 'Negative': '#e74c3c'}[sentiment]
        fig_monthly_stacked.add_trace(go.Bar(
            name=sentiment,
            x=monthly_sentiment_pct.index,
            y=monthly_sentiment_pct[sentiment],
            marker_color=color,
            text=monthly_sentiment_pct[sentiment].round(1).astype(str) + '%',
            textposition='inside',
        ))

fig_monthly_stacked.update_layout(
    barmode='stack',
    xaxis_title="Month",
    yaxis_title="Percentage (%)",
    title="Sentiment Proportion by Month",
    height=400,
    template="plotly_white",
    legend_title="Sentiment"
)

st.plotly_chart(fig_monthly_stacked, use_container_width=True)

min_date = df['review_date'].min().date()
max_date = df['review_date'].max().date()

st.markdown("#### Filter by Date Range")
col_date1, col_date2 = st.columns(2)

with col_date1:
    start_date = st.date_input("Start Date", value=min_date, min_value=min_date, max_value=max_date)
with col_date2:
    end_date = st.date_input("End Date", value=max_date, min_value=min_date, max_value=max_date)

if start_date <= end_date:
    date_filtered_df = df[(df['review_date'].dt.date >= start_date) & (df['review_date'].dt.date <= end_date)]

    col_date_metric1, col_date_metric2, col_date_metric3 = st.columns(3)

    with col_date_metric1:
        st.metric("Reviews in Range", len(date_filtered_df))
    with col_date_metric2:
        avg_score = date_filtered_df['sentiment_score'].mean()
        st.metric("Avg Sentiment Score", f"{avg_score:.3f}")
    with col_date_metric3:
        pos_pct = (len(date_filtered_df[date_filtered_df['sentiment'] == 'Positive']) / len(
            date_filtered_df) * 100) if len(date_filtered_df) > 0 else 0
        st.metric("Positive %", f"{pos_pct:.1f}%")
else:
    st.error("Start date must be before or equal to end date")

st.markdown("---")
st.markdown("**Data Science Project** | Sentiment Analysis using NLTK VADER | Built with Streamlit 🎈")
