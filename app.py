
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="CustomerMind AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = BASE_DIR / "outputs"
EVALUATION_DIR = BASE_DIR / "evaluation"

# --------------------------------------------------
# DESIGN
# --------------------------------------------------

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

[data-testid="stMetric"] {
    border: 1px solid rgba(128,128,128,0.25);
    padding: 20px;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    font-size: 30px;
    font-weight: 600;
}

.main-header {
    font-size: 38px;
    font-weight: 700;
    margin-bottom: 0px;
}

.subtitle {
    color: #8290A5;
    font-size: 16px;
    margin-bottom: 25px;
}

</style>
""", unsafe_allow_html=True)

COLORS = {
    "Positive": "#2BAE88",
    "Negative": "#E16B6B",
    "Mixed": "#E8B44E",
    "Neutral": "#94A3B8"
}

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data():

    return {
        "reviews": pd.read_csv(
            OUTPUTS_DIR / "analytics_reviews.csv"
        ),
        "aspects": pd.read_csv(
            OUTPUTS_DIR / "analytics_aspects.csv"
        ),
        "needs": pd.read_csv(
            OUTPUTS_DIR / "analytics_needs.csv"
        ),
        "complaints": pd.read_csv(
            OUTPUTS_DIR / "analytics_complaints.csv"
        ),
        "actions": pd.read_csv(
            OUTPUTS_DIR / "analytics_actions.csv"
        ),
        "sentiment": pd.read_csv(
            OUTPUTS_DIR / "sentiment_summary.csv"
        ),
        "topics": pd.read_csv(
            OUTPUTS_DIR / "topic_summary.csv"
        ),
        "priority": pd.read_csv(
            OUTPUTS_DIR / "issue_priority.csv"
        ),
        "sentiment_metrics": pd.read_csv(
            EVALUATION_DIR / "sentiment_metrics.csv"
        ),
        "advanced_metrics": pd.read_csv(
            EVALUATION_DIR / "advanced_metrics.csv"
        )
    }


try:
    data = load_data()

except FileNotFoundError as error:
    st.error(f"Required data file not found: {error}")
    st.stop()

reviews = data["reviews"]
aspects = data["aspects"]
needs = data["needs"]
complaints = data["complaints"]
actions = data["actions"]
sentiment = data["sentiment"]
topics = data["topics"]
priority = data["priority"]
sentiment_metrics = data["sentiment_metrics"]
advanced_metrics = data["advanced_metrics"]

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("🧠 CustomerMind AI")

    st.caption(
        "Intelligent Customer Insight Engine"
    )

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Sentiment & Topics",
            "Issue Prioritization",
            "Customer Insights",
            "Prompt Evaluation"
        ]
    )

    st.divider()

    st.markdown("### Project Information")

    st.write("Industry: Fashion & Retail")
    st.write("Model: Gemini 3.5 Flash-Lite")
    st.write("Analysis: Few-shot Prompting")
    st.write("Evaluation sample: 30 reviews")

    st.divider()

    st.caption("Developed by")
    st.caption("Eylül Nesli")
    st.caption("Cansu Aydemir")
    st.caption("Ayşe Nazlı Yılmaz")

    st.caption(
        "Bahçeşehir University | Software Engineering"
    )

# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

if page == "Overview":

    st.markdown(
        '<div class="main-header">Customer Intelligence Overview</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Transforming customer feedback into actionable business insights.</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Processed Reviews", 100)

    col2.metric(
        "Schema Validity",
        f"{len(reviews) / 100:.0%}"
    )

    col3.metric(
        "Verified Aspects",
        len(aspects)
    )

    col4.metric(
        "Top Priority Issue",
        priority.iloc[0]["topic"]
    )

    st.write("")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Customer Need Records",
        len(needs)
    )

    col2.metric(
        "Complaint Records",
        len(complaints)
    )

    col3.metric(
        "Generated Business Actions",
        len(actions)
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Sentiment Distribution")

        fig = px.pie(
            sentiment,
            names="sentiment",
            values="count",
            hole=0.55,
            color="sentiment",
            color_discrete_map=COLORS
        )

        fig.update_traces(
            textposition="inside",
            textinfo="percent+label"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        st.subheader("Top Customer Issues")

        fig = px.bar(
            priority.head(5).sort_values(
                "priority_score"
            ),
            x="priority_score",
            y="topic",
            orientation="h",
            text="priority_score",
            color_discrete_sequence=["#547FC4"]
        )

        fig.update_layout(
            xaxis_title="Priority Score",
            yaxis_title=None
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Executive Insights")

    st.markdown("""
    - **Size & Fit** is the highest-priority issue
      under the proposed scoring framework.
    - **Design & Style** is the most frequently
      discussed product topic.
    - Few-shot prompting achieved the highest
      sentiment classification accuracy.
    - Structured prompting performed better in
      topic classification, severity prediction
      and exact evidence matching.
    """)

    st.info(
        "The analysis uses a rating-balanced sample. "
        "Sentiment percentages should not be interpreted "
        "as population-level customer satisfaction."
    )

# --------------------------------------------------
# SENTIMENT AND TOPICS
# --------------------------------------------------

elif page == "Sentiment & Topics":

    st.title("Sentiment & Topic Analysis")

    st.caption(
        "Explore customer opinions and product-level feedback."
    )

    selected_sentiments = st.multiselect(
        "Filter by overall sentiment",
        options=sorted(
            reviews["overall_sentiment"].unique()
        ),
        default=sorted(
            reviews["overall_sentiment"].unique()
        )
    )

    filtered_reviews = reviews[
        reviews["overall_sentiment"].isin(
            selected_sentiments
        )
    ]

    filtered_aspects = aspects[
        aspects["review_id"].isin(
            filtered_reviews["review_id"]
        )
    ]

    st.metric(
        "Matching Reviews",
        len(filtered_reviews)
    )

    if filtered_reviews.empty:

        st.warning("No reviews match the selected filters.")

    else:

        sentiment_counts = (
            filtered_reviews["overall_sentiment"]
            .value_counts()
            .rename_axis("sentiment")
            .reset_index(name="count")
        )

        topic_counts = (
            filtered_aspects.groupby("topic")["review_id"]
            .nunique()
            .reset_index(name="frequency")
            .sort_values("frequency")
        )

        left, right = st.columns(2)

        with left:

            fig = px.pie(
                sentiment_counts,
                names="sentiment",
                values="count",
                hole=0.5,
                color="sentiment",
                color_discrete_map=COLORS,
                title="Overall Sentiment"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with right:

            fig = px.bar(
                topic_counts,
                x="frequency",
                y="topic",
                orientation="h",
                text="frequency",
                title="Topic Frequency",
                color_discrete_sequence=["#547FC4"]
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.subheader("Aspect-Level Sentiment")

        aspect_counts = (
            filtered_aspects
            .groupby(["topic", "sentiment"])["review_id"]
            .nunique()
            .reset_index(name="count")
        )

        fig = px.bar(
            aspect_counts,
            x="topic",
            y="count",
            color="sentiment",
            color_discrete_map=COLORS,
            barmode="group"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "A review may contribute to multiple topics "
            "and aspect-level sentiment categories."
        )

        st.subheader("Evidence Explorer")

        st.dataframe(
            filtered_aspects[
                ["review_id", "topic", "sentiment", "evidence"]
            ],
            use_container_width=True,
            hide_index=True
        )

# --------------------------------------------------
# ISSUE PRIORITIZATION
# --------------------------------------------------

elif page == "Issue Prioritization":

    st.title("Issue Prioritization")

    st.caption(
        "Identify customer problems requiring business attention."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Highest Priority",
        priority.iloc[0]["topic"]
    )

    col2.metric(
        "Priority Score",
        int(priority.iloc[0]["priority_score"])
    )

    col3.metric(
        "Affected Reviews",
        int(priority.iloc[0]["complaint_frequency"])
    )

    st.divider()

    fig = px.bar(
        priority.sort_values("priority_score"),
        x="priority_score",
        y="topic",
        orientation="h",
        color="average_severity",
        color_continuous_scale="OrRd",
        text="priority_score",
        hover_data=["complaint_frequency"]
    )

    fig.update_layout(
        xaxis_title="Priority Score",
        yaxis_title=None
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Frequency vs. Severity")

    fig = px.scatter(
        priority,
        x="complaint_frequency",
        y="average_severity",
        size="priority_score",
        color="topic",
        hover_name="topic",
        size_max=50
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Issue Ranking")

    st.dataframe(
        priority.round(2),
        use_container_width=True,
        hide_index=True
    )

    with st.expander("How is the priority score calculated?"):

        st.latex(
            r"Priority = Frequency \times Average\ Severity"
        )

        st.write(
            "Severity weights: None = 0, Low = 1, "
            "Medium = 2, High = 3."
        )

        st.caption(
            "This is a heuristic scoring framework. "
            "Review-level severity is applied to "
            "negative or mixed topics. It is not "
            "a validated financial risk model."
        )

# --------------------------------------------------
# CUSTOMER INSIGHTS
# --------------------------------------------------

elif page == "Customer Insights":

    st.title("Customer Insights")

    st.caption(
        "Explore extracted needs, complaints and business actions."
    )

    search = st.text_input(
        "Search customer insights",
        placeholder="e.g. fabric, sizing, quality..."
    )

    def filter_text(df, column):

        if not search:
            return df

        return df[
            df[column].str.contains(
                search,
                case=False,
                na=False,
                regex=False
            )
        ]

    tab1, tab2, tab3, tab4 = st.tabs([
        "Customer Needs",
        "Complaints",
        "Business Actions",
        "Review Explorer"
    ])

    with tab1:

        filtered = filter_text(
            needs, "customer_need"
        )

        st.metric("Matching Records", len(filtered))

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Customer Needs",
            filtered.to_csv(index=False),
            file_name="customer_needs.csv",
            mime="text/csv"
        )

    with tab2:

        filtered = filter_text(
            complaints, "complaint"
        )

        st.metric("Matching Records", len(filtered))

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Complaints",
            filtered.to_csv(index=False),
            file_name="customer_complaints.csv",
            mime="text/csv"
        )

    with tab3:

        filtered = filter_text(
            actions, "business_action"
        )

        st.metric("Matching Records", len(filtered))

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Business Actions",
            filtered.to_csv(index=False),
            file_name="business_actions.csv",
            mime="text/csv"
        )

    with tab4:

        selected_id = st.selectbox(
            "Select Review ID",
            sorted(reviews["review_id"].unique())
        )

        selected_review = reviews[
            reviews["review_id"] == selected_id
        ].iloc[0]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Rating",
            int(selected_review["rating"])
        )

        col2.metric(
            "Sentiment",
            selected_review["overall_sentiment"]
        )

        col3.metric(
            "Severity",
            selected_review["issue_severity"]
        )

        st.subheader("Original Customer Review")

        sampled = pd.read_csv(
            BASE_DIR / "data" / "sampled_reviews.csv"
        )

        original = sampled[
            sampled["review_id"] == selected_id
        ]

        if not original.empty:

            st.write(
                original.iloc[0]["review_text"]
            )

        st.subheader("Verified Evidence")

        st.dataframe(
            aspects[
                aspects["review_id"] == selected_id
            ][["topic", "sentiment", "evidence"]],
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Customer Needs")

        for need in needs[
            needs["review_id"] == selected_id
        ]["customer_need"]:

            st.write("•", need)

        st.subheader("Complaints")

        for complaint in complaints[
            complaints["review_id"] == selected_id
        ]["complaint"]:

            st.write("•", complaint)

        st.subheader("Suggested Business Actions")

        for action in actions[
            actions["review_id"] == selected_id
        ]["business_action"]:

            st.write("•", action)

    st.warning(
        "Needs, complaints and business actions are "
        "AI-generated interpretations and require "
        "human review before business implementation."
    )

# --------------------------------------------------
# PROMPT EVALUATION
# --------------------------------------------------

elif page == "Prompt Evaluation":

    st.title("Prompt Engineering Evaluation")

    st.caption(
        "Comparative evaluation using the same 30 customer reviews."
    )

    best = sentiment_metrics.loc[
        sentiment_metrics["accuracy"].idxmax()
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Best Sentiment Strategy",
        best["prompt_type"].replace("_", " ").title()
    )

    col2.metric(
        "Best Accuracy",
        f'{best["accuracy"]:.2%}'
    )

    col3.metric(
        "Best Macro F1",
        f'{sentiment_metrics["f1_score"].max():.2%}'
    )

    st.divider()

    st.subheader("Sentiment Performance")

    comparison = sentiment_metrics.melt(
        id_vars="prompt_type",
        value_vars=[
            "accuracy",
            "precision",
            "recall",
            "f1_score"
        ],
        var_name="metric",
        value_name="score"
    )

    fig = px.bar(
        comparison,
        x="metric",
        y="score",
        color="prompt_type",
        barmode="group",
        text_auto=".1%",
        color_discrete_sequence=[
            "#94A3B8",
            "#547FC4",
            "#2BAE88"
        ]
    )

    fig.update_yaxes(
        tickformat=".0%",
        range=[0, 1.12]
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        sentiment_metrics.style.format({
            "accuracy": "{:.2%}",
            "precision": "{:.2%}",
            "recall": "{:.2%}",
            "f1_score": "{:.2%}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Advanced Performance")

    advanced_comparison = advanced_metrics.melt(
        id_vars="prompt_type",
        value_vars=[
            "topic_f1",
            "severity_accuracy",
            "json_validity",
            "schema_validity",
            "fully_grounded_review_rate",
            "evidence_grounding_rate"
        ],
        var_name="metric",
        value_name="score"
    )

    fig = px.bar(
        advanced_comparison,
        x="metric",
        y="score",
        color="prompt_type",
        barmode="group",
        text_auto=".1%",
        color_discrete_sequence=[
            "#547FC4",
            "#2BAE88"
        ]
    )

    fig.update_yaxes(
        tickformat=".0%",
        range=[0, 1.12]
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Confusion Matrix")

    selected_prompt = st.selectbox(
        "Select Prompt Strategy",
        ["zero_shot", "structured", "few_shot"]
    )

    matrix = pd.read_csv(
        EVALUATION_DIR /
        f"{selected_prompt}_confusion_matrix.csv",
        index_col=0
    )

    fig = px.imshow(
        matrix,
        text_auto=True,
        color_continuous_scale="Blues",
        labels={
            "x": "Predicted Sentiment",
            "y": "Reference Sentiment",
            "color": "Count"
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Critical Evaluation")

    st.markdown("""
    - Few-shot prompting achieved the highest sentiment
      accuracy and macro F1 score.
    - Structured prompting achieved better topic
      classification and severity accuracy.
    - Exact evidence matching was stronger under
      the structured strategy.
    - Additional instructions do not necessarily
      improve every performance metric.
    - A task-specific hybrid strategy could be
      investigated in future work.
    """)

    with st.expander("Experimental Limitations"):

        st.markdown("""
        - Small evaluation sample of 30 reviews.
        - AI-assisted reference annotations.
        - No Neutral examples in the reference dataset.
        - Rating-balanced rather than representative sampling.
        - Evidence matching checks textual presence,
          not semantic correctness.
        - Multiple prompt changes prevent isolation
          of the effect of few-shot examples.
        - Advanced metrics are not directly comparable
          with the unconstrained zero-shot output.
        - The proposed hybrid strategy has not been tested.
        """)

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "CustomerMind AI | Prompt Engineering & Generative AI "
    "| Academic Research Project | 2026"
)
