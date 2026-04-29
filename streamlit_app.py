# ============================================================
# Video Game Sales Predictor — Final Data Science Project
# Business case: help game publishers forecast likely global sales
# before launch using historical game data.
# ============================================================

import json
import math
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore")


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="GameLaunch Forecaster",
    page_icon="🎮",
    layout="wide",
)

TARGET = "Global_Sales"
INPUT_COLUMNS = ["Platform", "Genre", "Publisher", "Year"]
CATEGORY_COLUMNS = ["Platform", "Genre", "Publisher"]
RANDOM_STATE = 42


# ============================================================
# CUSTOM FEATURE ENGINEERING
# ============================================================

class HistoricalSalesEncoder(BaseEstimator, TransformerMixin):
    """
    This transformer creates business-friendly features from categories.

    Example:
    Instead of simply saying "Publisher = Nintendo", it turns that into:
    - Nintendo's historical average sales
    - Nintendo's historical number of releases

    This is useful because a publisher's past performance can help estimate
    expected future performance.
    """

    def __init__(self, columns=("Platform", "Genre", "Publisher"), year_col="Year", smoothing=10):
        self.columns = list(columns)
        self.year_col = year_col
        self.smoothing = smoothing

    def fit(self, X, y):
        X = pd.DataFrame(X).copy()
        self.global_mean_ = float(np.mean(y))
        self.maps_mean_ = {}
        self.maps_count_ = {}

        for col in self.columns:
            key = X[col].astype(str).fillna("Unknown")

            stats = (
                pd.DataFrame({col: key, "target": y})
                .groupby(col)["target"]
                .agg(["mean", "count"])
            )

            # Smoothing prevents tiny publishers with only one hit game
            # from getting an unrealistically high average.
            smooth_mean = (
                stats["count"] * stats["mean"] + self.smoothing * self.global_mean_
            ) / (stats["count"] + self.smoothing)

            self.maps_mean_[col] = smooth_mean.to_dict()
            self.maps_count_[col] = stats["count"].to_dict()

        self.max_year_ = int(pd.to_numeric(X[self.year_col], errors="coerce").max())
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        year = pd.to_numeric(X[self.year_col], errors="coerce").fillna(self.max_year_)

        features = pd.DataFrame(index=X.index)

        # Basic time features
        features["Year"] = year
        features["Years_Since_1980"] = year - 1980
        features["Is_Modern_Era"] = (year >= 2005).astype(int)
        features["Is_HD_Era"] = (year >= 2013).astype(int)

        # Historical category features
        for col in self.columns:
            key = X[col].astype(str).fillna("Unknown")

            features[f"{col}_Historical_LogSales"] = (
                key.map(self.maps_mean_[col]).fillna(self.global_mean_)
            )

            # log1p keeps very large publisher/platform counts from dominating.
            features[f"{col}_Release_Count"] = np.log1p(
                key.map(self.maps_count_[col]).fillna(0)
            )

        return features.values

    def get_feature_names_out(self, input_features=None):
        names = ["Year", "Years_Since_1980", "Is_Modern_Era", "Is_HD_Era"]

        for col in self.columns:
            names.extend([
                f"{col}_Historical_LogSales",
                f"{col}_Release_Count",
            ])

        return np.array(names, dtype=object)


def make_preprocessor():
    return Pipeline([
        ("encoder", HistoricalSalesEncoder()),
        ("scale", StandardScaler()),
    ])


def make_models():
    """
    Six models are included. The assignment asks for at least five.
    """
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=3.0, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeRegressor(
            max_depth=8,
            min_samples_leaf=20,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=12,
            min_samples_leaf=3,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=160,
            learning_rate=0.05,
            max_depth=3,
            random_state=RANDOM_STATE,
        ),
        "KNN Regressor": KNeighborsRegressor(n_neighbors=15),
    }


# ============================================================
# DATA AND MODEL LOADING
# ============================================================

@st.cache_data
def load_data():
    df = pd.read_csv("vgsales.csv")
    raw_rows = len(df)

    # We need Year and Publisher for prediction.
    df = df.dropna(subset=["Year", "Publisher"]).copy()
    df["Year"] = df["Year"].astype(int)

    return df, raw_rows


@st.cache_resource(show_spinner=False)
def train_all_models(df):
    X = df[INPUT_COLUMNS]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )

    # We train on log sales because video game sales are extremely skewed:
    # most games sell small amounts, but a few games sell tens of millions.
    y_train_log = np.log1p(y_train)
    y_test_log = np.log1p(y_test)

    trained_models = {}
    rows = []

    for model_name, estimator in make_models().items():
        pipe = Pipeline([
            ("preprocessor", make_preprocessor()),
            ("model", estimator),
        ])

        pipe.fit(X_train, y_train_log)

        pred_log = pipe.predict(X_test)
        pred_sales = np.expm1(pred_log).clip(0)

        rows.append({
            "Model": model_name,
            "Log MAE": mean_absolute_error(y_test_log, pred_log),
            "Log RMSE": math.sqrt(mean_squared_error(y_test_log, pred_log)),
            "Log R²": r2_score(y_test_log, pred_log),
            "MAE (M sales)": mean_absolute_error(y_test, pred_sales),
            "RMSE (M sales)": math.sqrt(mean_squared_error(y_test, pred_sales)),
            "R² original scale": r2_score(y_test, pred_sales),
        })

        trained_models[model_name] = pipe

    results = pd.DataFrame(rows).sort_values("Log R²", ascending=False).reset_index(drop=True)

    return trained_models, results, X_train, X_test, y_train, y_test


def predict_sales(model, platform, genre, publisher, year):
    input_df = pd.DataFrame([{
        "Platform": platform,
        "Genre": genre,
        "Publisher": publisher,
        "Year": int(year),
    }])

    pred_log = model.predict(input_df)[0]
    pred_sales = float(np.expm1(pred_log))

    # A negative sales prediction makes no business sense.
    return max(pred_sales, 0)


def sales_tier(predicted_sales):
    if predicted_sales < 0.10:
        return "Very small / niche release"
    if predicted_sales < 1.00:
        return "Moderate commercial release"
    if predicted_sales < 5.00:
        return "Strong performer"
    return "Potential blockbuster"


def format_millions(value):
    return f"{value:.2f}M"


def get_feature_names(model):
    encoder = model.named_steps["preprocessor"].named_steps["encoder"]
    return encoder.get_feature_names_out()


def make_bar_chart(data, x_col, y_col, title, xlabel, ylabel, horizontal=False, value_format=None):
    fig, ax = plt.subplots(figsize=(9, 5))

    if horizontal:
        ax.barh(data[y_col], data[x_col])
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.invert_yaxis()
    else:
        ax.bar(data[x_col], data[y_col])
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=35)

    ax.set_title(title, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)

    if value_format is not None:
        if horizontal:
            for i, v in enumerate(data[x_col]):
                ax.text(v, i, value_format(v), va="center", fontsize=9)
        else:
            for i, v in enumerate(data[y_col]):
                ax.text(i, v, value_format(v), ha="center", va="bottom", fontsize=9)

    st.pyplot(fig)


# ============================================================
# MAIN APP
# ============================================================

try:
    df, raw_rows = load_data()
except FileNotFoundError:
    st.error("Could not find `vgsales.csv`. Make sure the CSV file is in the same folder as `streamlit_app.py`.")
    st.stop()

with st.spinner("Training models..."):
    trained_models, model_results, X_train, X_test, y_train, y_test = train_all_models(df)

platform_options = sorted(df["Platform"].dropna().unique())
genre_options = sorted(df["Genre"].dropna().unique())
publisher_options = sorted(df["Publisher"].dropna().unique())

top_publishers = (
    df.groupby("Publisher")["Global_Sales"]
    .sum()
    .sort_values(ascending=False)
    .head(20)
    .index
    .tolist()
)

# Sidebar
st.sidebar.title("🎮 GameLaunch Forecaster")
st.sidebar.caption("Video Game Sales Predictor")
st.sidebar.markdown("---")

page = st.sidebar.selectbox(
    "Navigate",
    [
        "1. Business Case & Data",
        "2. Data Visualization",
        "3. Prediction Models",
        "4. Explainable AI",
        "5. W&B Hyperparameter Tuning",
        "6. Conclusion",
    ],
)

st.sidebar.markdown("---")
st.sidebar.metric("Rows after cleaning", f"{len(df):,}")
st.sidebar.metric("Target", "Global_Sales")


# ============================================================
# PAGE 1 — BUSINESS CASE AND DATA
# ============================================================

if page == "1. Business Case & Data":
    st.title("🎮 Video Game Sales Predictor")
    st.subheader("Business case: help game publishers forecast global game sales before launch")

    st.markdown(
        """
        Game publishers need to decide **how much money to spend on marketing, distribution,
        platform partnerships, and launch planning** before they know how well a game will sell.

        This app uses historical video game sales data to estimate:

        > **How many millions of copies a new game might sell globally based on its platform, genre,
        publisher, and release year.**

        The app is designed for a **game publishing manager** who wants a quick decision-support tool
        before launching a new title.
        """
    )

    st.info(
        """
        Important modeling choice: the app does **not** use `NA_Sales`, `EU_Sales`, `JP_Sales`,
        or `Other_Sales` as prediction inputs. Those regional sales numbers are only known after launch,
        so using them would be data leakage. We only use pre-launch style information:
        **Platform, Genre, Publisher, and Year**.
        """
    )

    st.markdown("---")
    st.subheader("Dataset Overview")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Original rows", f"{raw_rows:,}")
    c2.metric("Rows used", f"{len(df):,}")
    c3.metric("Platforms", df["Platform"].nunique())
    c4.metric("Publishers", df["Publisher"].nunique())

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Genres", df["Genre"].nunique())
    c6.metric("Year range", f"{df['Year'].min()}–{df['Year'].max()}")
    c7.metric("Average global sales", format_millions(df["Global_Sales"].mean()))
    c8.metric("Median global sales", format_millions(df["Global_Sales"].median()))

    st.markdown("---")
    st.subheader("Column Meaning")

    data_dictionary = pd.DataFrame({
        "Column": [
            "Name",
            "Platform",
            "Year",
            "Genre",
            "Publisher",
            "NA_Sales",
            "EU_Sales",
            "JP_Sales",
            "Other_Sales",
            "Global_Sales",
        ],
        "Meaning": [
            "Game title",
            "Console or system where the game was released",
            "Release year",
            "Game category, such as Sports, Action, RPG, Racing",
            "Company that published the game",
            "Sales in North America, in millions",
            "Sales in Europe, in millions",
            "Sales in Japan, in millions",
            "Sales in other regions, in millions",
            "Total worldwide sales, in millions — this is the target variable",
        ],
    })

    st.dataframe(data_dictionary, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("Preview the Data")
    rows_to_show = st.slider("Rows to preview", 5, 50, 10)
    st.dataframe(df.head(rows_to_show), use_container_width=True)

    st.markdown("---")
    st.subheader("Missing Values After Cleaning")
    missing = df.isna().sum()
    if missing.sum() == 0:
        st.success("No missing values remain after removing rows without Year or Publisher.")
    else:
        st.dataframe(missing[missing > 0].reset_index().rename(columns={"index": "Column", 0: "Missing values"}))


# ============================================================
# PAGE 2 — DATA VISUALIZATION
# ============================================================

elif page == "2. Data Visualization":
    st.title("📊 Data Visualization")
    st.markdown("These visualizations explain the business context before we build the prediction model.")

    st.markdown("---")
    st.subheader("1. Which genres sell the most globally?")

    genre_sales = (
        df.groupby("Genre")["Global_Sales"]
        .agg(["sum", "mean", "count"])
        .reset_index()
        .sort_values("sum", ascending=False)
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=genre_sales, x="Genre", y="sum", ax=ax)
    ax.set_title("Total Global Sales by Genre", fontweight="bold")
    ax.set_xlabel("Genre")
    ax.set_ylabel("Total Global Sales (millions)")
    ax.tick_params(axis="x", rotation=35)
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig)

    st.markdown(
        """
        **Business insight:** High total sales usually come from genres with both strong demand and many releases.
        This matters because a publisher choosing a genre is also choosing a market size.
        """
    )

    st.markdown("---")
    st.subheader("2. Which platforms have the largest historical markets?")

    platform_sales = (
        df.groupby("Platform")["Global_Sales"]
        .sum()
        .sort_values(ascending=False)
        .head(12)
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=platform_sales, x="Platform", y="Global_Sales", ax=ax)
    ax.set_title("Top 12 Platforms by Total Global Sales", fontweight="bold")
    ax.set_xlabel("Platform")
    ax.set_ylabel("Total Global Sales (millions)")
    ax.tick_params(axis="x", rotation=35)
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig)

    st.markdown(
        """
        **Business insight:** Platform choice affects commercial potential. A game released on a historically
        strong platform has access to a larger installed player base.
        """
    )

    st.markdown("---")
    st.subheader("3. Regional sales distribution")

    regional_totals = df[["NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales"]].sum()
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.pie(
        regional_totals,
        labels=["North America", "Europe", "Japan", "Other"],
        autopct="%1.1f%%",
        startangle=90,
    )
    ax.set_title("Share of Total Sales by Region", fontweight="bold")
    ax.axis("equal")
    st.pyplot(fig)

    st.markdown(
        """
        **Business insight:** Regional demand is not equal. This can guide marketing localization,
        language support, and launch-region priorities.
        """
    )

    st.markdown("---")
    st.subheader("4. How have global game sales changed over time?")

    yearly_sales = (
        df.groupby("Year")["Global_Sales"]
        .sum()
        .reset_index()
        .sort_values("Year")
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(yearly_sales["Year"], yearly_sales["Global_Sales"], marker="o")
    ax.set_title("Total Global Sales Over Time", fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Global Sales (millions)")
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig)

    st.markdown(
        """
        **Business insight:** The market changes over time. Older console cycles and newer platform shifts
        affect sales expectations, so Year is useful in prediction.
        """
    )

    st.markdown("---")
    st.subheader("5. Which publishers dominate global sales?")

    publisher_sales = (
        df.groupby("Publisher")["Global_Sales"]
        .sum()
        .sort_values(ascending=False)
        .head(12)
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=publisher_sales, y="Publisher", x="Global_Sales", ax=ax)
    ax.set_title("Top 12 Publishers by Total Global Sales", fontweight="bold")
    ax.set_xlabel("Total Global Sales (millions)")
    ax.set_ylabel("Publisher")
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig)

    st.markdown(
        """
        **Business insight:** Publisher reputation and distribution power matter. Large publishers often have
        stronger franchises, larger marketing budgets, and better retail or digital reach.
        """
    )

    st.markdown("---")
    st.subheader("6. Interactive sales explorer")

    col1, col2 = st.columns(2)
    with col1:
        selected_group = st.selectbox("Group by", ["Genre", "Platform", "Publisher"])
    with col2:
        metric = st.selectbox("Metric", ["Total sales", "Average sales", "Number of games"])

    if metric == "Total sales":
        grouped = df.groupby(selected_group)["Global_Sales"].sum().sort_values(ascending=False)
        y_label = "Total Global Sales (millions)"
    elif metric == "Average sales":
        grouped = df.groupby(selected_group)["Global_Sales"].mean().sort_values(ascending=False)
        y_label = "Average Global Sales (millions)"
    else:
        grouped = df.groupby(selected_group)["Global_Sales"].count().sort_values(ascending=False)
        y_label = "Number of Games"

    top_n = st.slider("How many categories to show?", 5, 25, 10)

    grouped_df = grouped.head(top_n).reset_index()
    grouped_df.columns = [selected_group, "Value"]

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=grouped_df, x=selected_group, y="Value", ax=ax)
    ax.set_title(f"{metric} by {selected_group}", fontweight="bold")
    ax.set_xlabel(selected_group)
    ax.set_ylabel(y_label)
    ax.tick_params(axis="x", rotation=35)
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig)


# ============================================================
# PAGE 3 — PREDICTION MODELS
# ============================================================

elif page == "3. Prediction Models":
    st.title("📈 Prediction Models")
    st.markdown(
        """
        This page trains multiple Scikit-Learn regression models to predict **Global_Sales**.
        The target is measured in **millions of copies sold**.
        """
    )

    st.info(
        """
        The assignment asks for at least 5 models. This app includes 6:
        Linear Regression, Ridge Regression, Decision Tree, Random Forest, Gradient Boosting, and KNN Regressor.
        """
    )

    st.markdown("---")
    st.subheader("Model Performance")

    display_results = model_results.copy()
    for col in ["Log MAE", "Log RMSE", "Log R²", "MAE (M sales)", "RMSE (M sales)", "R² original scale"]:
        display_results[col] = display_results[col].round(4)

    st.dataframe(display_results, use_container_width=True, hide_index=True)

    st.caption(
        """
        We mainly compare models using **Log R²** and **Log RMSE** because video game sales are highly skewed.
        A few blockbuster games sell tens of millions, while most games sell below 1 million.
        """
    )

    best_model_name = model_results.iloc[0]["Model"]
    st.success(f"Best model by Log R²: **{best_model_name}**")

    st.markdown("---")
    st.subheader("Compare Model Performance")

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=model_results, x="Model", y="Log R²", ax=ax)
    ax.set_title("Model Comparison by Log R²", fontweight="bold")
    ax.set_xlabel("Model")
    ax.set_ylabel("Log R²")
    ax.tick_params(axis="x", rotation=35)
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig)

    st.markdown("---")
    st.subheader("Interactive Game Sales Prediction")

    selected_model_name = st.selectbox(
        "Choose model",
        list(trained_models.keys()),
        index=list(trained_models.keys()).index(best_model_name),
    )
    selected_model = trained_models[selected_model_name]

    col1, col2 = st.columns(2)
    with col1:
        platform = st.selectbox("Platform", platform_options, index=platform_options.index("PS2") if "PS2" in platform_options else 0)
        genre = st.selectbox("Genre", genre_options, index=genre_options.index("Action") if "Action" in genre_options else 0)
    with col2:
        publisher_default = top_publishers[0] if top_publishers else publisher_options[0]
        publisher = st.selectbox(
            "Publisher",
            publisher_options,
            index=publisher_options.index(publisher_default) if publisher_default in publisher_options else 0,
        )
        year = st.slider("Release Year", int(df["Year"].min()), max(2028, int(df["Year"].max())), int(df["Year"].max()))

    predicted_sales = predict_sales(selected_model, platform, genre, publisher, year)
    tier = sales_tier(predicted_sales)

    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted Global Sales", format_millions(predicted_sales))
    c2.metric("Business Tier", tier)
    c3.metric("Selected Model", selected_model_name)

    st.markdown("#### Benchmark against similar historical games")

    similar = df[
        (df["Platform"] == platform)
        & (df["Genre"] == genre)
        & (df["Publisher"] == publisher)
    ]

    b1, b2, b3 = st.columns(3)
    if len(similar) > 0:
        b1.metric("Similar games found", f"{len(similar):,}")
        b2.metric("Similar avg sales", format_millions(similar["Global_Sales"].mean()))
        b3.metric("Similar best seller", format_millions(similar["Global_Sales"].max()))

        st.dataframe(
            similar[["Name", "Platform", "Year", "Genre", "Publisher", "Global_Sales"]]
            .sort_values("Global_Sales", ascending=False)
            .head(10),
            use_container_width=True,
            hide_index=True,
        )
    else:
        b1.metric("Similar games found", "0")
        b2.metric("Similar avg sales", "N/A")
        b3.metric("Similar best seller", "N/A")
        st.warning("No exact historical match for this platform + genre + publisher combination.")

    st.markdown("---")
    st.subheader("How this solves the business problem")

    st.markdown(
        """
        A game publisher can use this tool before launch to:

        - estimate expected global sales,
        - decide whether a game needs a small, medium, or large marketing budget,
        - compare platform and genre choices,
        - check whether a new title is likely to be niche, moderate, strong, or blockbuster-level.
        """
    )


# ============================================================
# PAGE 4 — EXPLAINABLE AI
# ============================================================

elif page == "4. Explainable AI":
    st.title("✨ Explainable AI")
    st.markdown(
        """
        A model is more useful when we can explain **why** it makes a prediction.
        This page explains the main driving variables behind the sales prediction.
        """
    )

    selected_model_name = st.selectbox(
        "Choose model to explain",
        list(trained_models.keys()),
        index=list(trained_models.keys()).index(model_results.iloc[0]["Model"]),
    )
    selected_model = trained_models[selected_model_name]

    st.markdown("---")
    st.subheader("Permutation Importance on Original Inputs")

    st.markdown(
        """
        This shows how much model performance changes when each original input is shuffled.
        Bigger importance means the model relies more on that variable.
        """
    )

    try:
        perm = permutation_importance(
            selected_model,
            X_test,
            np.log1p(y_test),
            n_repeats=5,
            random_state=RANDOM_STATE,
            scoring="r2",
        )

        perm_df = pd.DataFrame({
            "Feature": INPUT_COLUMNS,
            "Importance": perm.importances_mean,
        }).sort_values("Importance", ascending=False)

        fig, ax = plt.subplots(figsize=(8, 4))
        sns.barplot(data=perm_df, y="Feature", x="Importance", ax=ax)
        ax.set_title(f"Permutation Importance — {selected_model_name}", fontweight="bold")
        ax.set_xlabel("Importance")
        ax.set_ylabel("Feature")
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig)

        st.dataframe(perm_df.round(4), use_container_width=True, hide_index=True)

    except Exception as e:
        st.warning(f"Could not compute permutation importance: {e}")

    st.markdown("---")
    st.subheader("SHAP / Model Internal Explanation")

    st.markdown(
        """
        The engineered model features include historical averages and release counts.
        These make the model easier to explain in business terms.
        """
    )

    feature_names = get_feature_names(selected_model)

    try:
        X_sample = X_test.sample(min(400, len(X_test)), random_state=RANDOM_STATE)
        X_transformed = selected_model.named_steps["preprocessor"].transform(X_sample)
        model_only = selected_model.named_steps["model"]

        shap_importance = None

        if selected_model_name in ["Random Forest", "Gradient Boosting", "Decision Tree"]:
            import shap
            explainer = shap.TreeExplainer(model_only)
            shap_values = explainer.shap_values(X_transformed)
            shap_importance = np.abs(shap_values).mean(axis=0)

        elif selected_model_name in ["Linear Regression", "Ridge Regression"]:
            # For linear models, absolute coefficients are stable and easy to explain.
            shap_importance = np.abs(model_only.coef_)

        else:
            # KNN does not have a simple built-in coefficient or fast SHAP explanation.
            shap_importance = None

        if shap_importance is not None:
            shap_df = (
                pd.DataFrame({
                    "Engineered Feature": feature_names,
                    "Importance": shap_importance,
                })
                .sort_values("Importance", ascending=False)
                .head(10)
            )

            fig, ax = plt.subplots(figsize=(9, 5))
            sns.barplot(data=shap_df, y="Engineered Feature", x="Importance", ax=ax)
            ax.set_title(f"Top Engineered Drivers — {selected_model_name}", fontweight="bold")
            ax.set_xlabel("Average absolute impact")
            ax.set_ylabel("Engineered feature")
            ax.spines[["top", "right"]].set_visible(False)
            st.pyplot(fig)

            st.dataframe(shap_df.round(4), use_container_width=True, hide_index=True)
        else:
            st.info("For KNN, use the permutation importance chart above. KNN has no simple coefficient-based explanation.")

    except Exception as e:
        st.warning(
            "SHAP explanation could not run in this environment, so use permutation importance above. "
            f"Technical detail: {e}"
        )

    st.markdown("---")
    st.subheader("Plain-English Interpretation")

    st.markdown(
        """
        The most important business drivers usually mean:

        - **Publisher historical sales:** publishers with stronger past sales tend to predict higher future sales.
        - **Platform historical sales:** some consoles historically had much larger game markets.
        - **Genre historical sales:** different genres have different demand levels.
        - **Release count:** a publisher or platform with many past games gives the model more confidence.
        - **Year:** sales patterns change over console generations and market cycles.
        """
    )


# ============================================================
# PAGE 5 — W&B HYPERPARAMETER TUNING
# ============================================================

elif page == "5. W&B Hyperparameter Tuning":
    st.title("🏃‍♂️ Weight & Biases Hyperparameter Tuning")
    st.markdown(
        """
        This page supports the final assignment requirement:
        **track model experiments and select the best model/parameters using Weight & Biases.**
        """
    )

    st.info(
        """
        The file `run_wandb_experiments.py` logs tuning experiments to W&B.
        The file `wandb_results.csv` is a local copy of the same experiment results so the app still works
        during presentation even if Wi-Fi or W&B login fails.
        """
    )

    try:
        wandb_results = pd.read_csv("wandb_results.csv")
        wandb_results = wandb_results.sort_values("log_r2", ascending=False).reset_index(drop=True)

        best = wandb_results.iloc[0]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Best model", best["model"])
        c2.metric("Best Log R²", f"{best['log_r2']:.4f}")
        c3.metric("Best Log RMSE", f"{best['log_rmse']:.4f}")
        c4.metric("MAE", f"{best['mae_millions']:.3f}M")

        st.markdown("#### Best parameters")
        st.code(best["params"], language="json")

        st.markdown("---")
        st.subheader("Experiment Table")
        display_cols = [
            "run_id",
            "model",
            "params",
            "log_r2",
            "log_rmse",
            "mae_millions",
            "rmse_millions",
            "training_seconds",
        ]
        st.dataframe(wandb_results[display_cols], use_container_width=True, hide_index=True)

        st.markdown("---")
        st.subheader("Best run by model family")

        best_by_model = (
            wandb_results.sort_values("log_r2", ascending=False)
            .groupby("model")
            .head(1)
            .sort_values("log_r2", ascending=False)
        )

        fig, ax = plt.subplots(figsize=(9, 5))
        sns.barplot(data=best_by_model, x="model", y="log_r2", ax=ax)
        ax.set_title("Best Hyperparameter Run by Model Family", fontweight="bold")
        ax.set_xlabel("Model")
        ax.set_ylabel("Log R²")
        ax.tick_params(axis="x", rotation=35)
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig)

    except FileNotFoundError:
        st.warning("`wandb_results.csv` was not found. Run `python run_wandb_experiments.py` first.")

    st.markdown("---")
    st.subheader("How to run W&B tracking")

    st.markdown("Run these commands in the project folder:")

    st.code(
        """
pip install -r requirements.txt
wandb login
python run_wandb_experiments.py
streamlit run streamlit_app.py
        """.strip(),
        language="bash",
    )

    st.markdown(
        """
        In your presentation, you can say:

        > We used W&B to track model family, hyperparameters, Log MAE, Log RMSE, Log R²,
        > original-scale MAE, original-scale RMSE, and training time. We selected the best model
        > based mainly on Log R² because the target variable is highly skewed.
        """
    )


# ============================================================
# PAGE 6 — CONCLUSION
# ============================================================

elif page == "6. Conclusion":
    st.title("✅ Conclusion")

    st.markdown(
        """
        ### Final Recommendation

        This app helps a game publisher make better launch decisions by estimating expected global sales
        before release. It does not replace expert business judgment, but it gives a fast data-driven baseline.

        ### What we learned

        - Game sales are highly skewed: most games sell less than 1 million, while a few become blockbusters.
        - Publisher history, platform history, genre, and release year are useful early indicators.
        - Random Forest and other tree-based models are useful because they can capture non-linear patterns.
        - Explainability is important because business users need to trust the recommendation.

        ### Business value

        A publishing manager can use the prediction to classify a planned game as:

        - niche release,
        - moderate commercial release,
        - strong performer,
        - potential blockbuster.

        That classification can guide marketing budget, platform strategy, launch planning, and regional focus.

        ### Limitations

        This dataset does not include marketing spend, review scores, development budget, franchise strength,
        digital store wishlists, or social media hype. Those would likely improve the model.

        ### Future improvement

        The next version of the app could include:

        - critic/user review scores,
        - marketing budget,
        - multiplayer vs single-player label,
        - franchise/sequel information,
        - digital sales and Steam/console store metrics.
        """
    )

    st.success("Project complete: business case, visualizations, 6 models, explainability, and W&B tuning are all included.")
