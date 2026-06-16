from flask import Flask, render_template, request
import os
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler

from sklearn.cluster import KMeans
from sklearn.cluster import AgglomerativeClustering

# from sklearn.metrics import silhouette_score
# from sklearn.metrics import davies_bouldin_score
# from sklearn.metrics import calinski_harabasz_score

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
PLOT_FOLDER = "static/plots"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PLOT_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/process", methods=["POST"])
def process():

    file = request.files["file"]

    if file.filename == "":
        return "Pilih file CSV terlebih dahulu"

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)

    file.save(filepath)

    df = pd.read_csv(filepath)

    # =====================
    # INFO DATASET
    # =====================

    total_rows = df.shape[0]
    total_cols = df.shape[1]

    missing_values = df.isnull().sum().sum()
    duplicates = df.duplicated().sum()

    # =====================
    # DESCRIPTIVE STATS
    # =====================

    stats_table = (
        df[["Age", "Annual Income (k$)", "Spending Score (1-100)"]]
        .describe()
        .round(2)
        .to_html(classes="table table-bordered table-striped")
    )

    # =====================
    # GENDER PIE CHART
    # =====================

    gender_counts = df["Gender"].value_counts()

    plt.figure(figsize=(6, 6))

    plt.pie(
        gender_counts,
        autopct=lambda pct: f"{pct:.0f}%\n({int(round(pct/100*gender_counts.sum()))})",
    )

    plt.legend(gender_counts.index, title="Gender", loc="best")

    plt.title("Distribusi Gender Pelanggan")

    plt.savefig("static/plots/gender.png", bbox_inches="tight")

    plt.close()

    # =====================
    # AGE HISTOGRAM
    # =====================

    plt.figure(figsize=(8, 5))

    sns.histplot(df["Age"], kde=True)

    plt.title("Distribusi Age")

    plt.savefig("static/plots/age.png", bbox_inches="tight")

    plt.close()

    # =====================
    # INCOME HISTOGRAM
    # =====================

    plt.figure(figsize=(8, 5))

    sns.histplot(df["Annual Income (k$)"], kde=True)

    plt.title("Distribusi Income")

    plt.savefig("static/plots/income.png", bbox_inches="tight")

    plt.close()

    # =====================
    # SPENDING HISTOGRAM
    # =====================

    plt.figure(figsize=(8, 5))

    sns.histplot(df["Spending Score (1-100)"], kde=True)

    plt.title("Distribusi Spending Score")

    plt.savefig("static/plots/spending.png", bbox_inches="tight")

    plt.close()

    # =====================
    # CORRELATION
    # =====================
    temp = df.copy()

    temp["Gender"] = temp["Gender"].map({"Male": 1, "Female": 0})

    temp = temp[["Gender", "Age", "Annual Income (k$)", "Spending Score (1-100)"]]

    corr = temp.corr()

    plt.figure(figsize=(8, 6))

    sns.heatmap(corr, annot=True, cmap="coolwarm")

    plt.title("Correlation Heatmap")

    plt.savefig("static/plots/correlation.png", bbox_inches="tight")

    plt.close()

    # =====================
    # OUTLIER
    # =====================

    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)

    sns.boxplot(y=df["Age"])

    plt.title("Age")

    plt.subplot(1, 3, 2)

    sns.boxplot(y=df["Annual Income (k$)"])

    plt.title("Income")

    plt.subplot(1, 3, 3)

    sns.boxplot(y=df["Spending Score (1-100)"])

    plt.title("Spending")

    plt.tight_layout()

    plt.savefig("static/plots/outlier.png", bbox_inches="tight")

    plt.close()

    # =====================
    # CUSTOMER ANALYSIS
    # =====================

    avg_age = round(df["Age"].mean(), 2)

    avg_income = round(df["Annual Income (k$)"].mean(), 2)

    avg_spending = round(df["Spending Score (1-100)"].mean(), 2)

    # =====================
    # PREPROCESSING
    # =====================

    df_prep = df.copy()

    # Missing Value Handling
    missing_before = df_prep.isnull().sum().sum()

    df_prep = df_prep.dropna()

    missing_after = df_prep.isnull().sum().sum()

    # Duplicate Handling
    duplicate_before = df_prep.duplicated().sum()

    df_prep = df_prep.drop_duplicates()

    duplicate_after = df_prep.duplicated().sum()

    # =====================
    # ENCODING
    # =====================

    encoder = LabelEncoder()

    df_prep["Gender"] = encoder.fit_transform(df_prep["Gender"])

    encoding_table = (
        df_prep[["Gender", "Age", "Annual Income (k$)", "Spending Score (1-100)"]]
        .head(10)
        .to_html(classes="table table-bordered table-striped", index=False)
    )

    # =====================
    # NORMALIZATION
    # =====================

    features = ["Gender", "Age", "Annual Income (k$)", "Spending Score (1-100)"]

    minmax = MinMaxScaler()

    normalized_data = minmax.fit_transform(df_prep[features])

    normalized_df = pd.DataFrame(normalized_data, columns=features)

    normalization_table = (
        normalized_df.head(10)
        .round(4)
        .to_html(classes="table table-bordered table-striped", index=False)
    )

    # =====================
    # STANDARDIZATION
    # =====================

    standard = StandardScaler()

    standardized_data = standard.fit_transform(df_prep[features])

    standardized_df = pd.DataFrame(standardized_data, columns=features)

    standardization_table = (
        standardized_df.head(10)
        .round(4)
        .to_html(classes="table table-bordered table-striped", index=False)
    )

    # =====================
    # COMPARISON TABLE
    # =====================

    comparison_table = pd.DataFrame(
        {
            "Metode": [
                "Normalization (MinMaxScaler)",
                "Standardization (StandardScaler)",
            ],
            "Range Data": ["0 - 1", "Tidak terbatas"],
            "Mean": ["-", "≈ 0"],
            "Std Dev": ["-", "≈ 1"],
        }
    )

    comparison_table = comparison_table.to_html(
        classes="table table-bordered table-striped", index=False
    )

    # =====================
    # FEATURE ENGINEERING
    # =====================

    # ---------------------------------
    # Feature 1 : Spending_Income_Ratio
    # ---------------------------------
    # Mengukur tingkat konsumtif pelanggan
    # berdasarkan spending score dibanding income

    df_prep["Spending_Income_Ratio"] = (
        df_prep["Spending Score (1-100)"] / df_prep["Annual Income (k$)"]
    ).round(2)

    # ---------------------------------
    # Feature 2 : Age_Group
    # ---------------------------------
    # Mengelompokkan pelanggan berdasarkan umur

    df_prep["Age_Group"] = pd.cut(
        df_prep["Age"],
        bins=[0, 25, 40, 60, 100],
        labels=["Young", "Adult", "Middle Age", "Senior"],
    )

    # ---------------------------------
    # Statistik Feature Baru
    # ---------------------------------

    avg_ratio = round(df_prep["Spending_Income_Ratio"].mean(), 2)

    young_count = (df_prep["Age_Group"] == "Young").sum()

    adult_count = (df_prep["Age_Group"] == "Adult").sum()

    middle_count = (df_prep["Age_Group"] == "Middle Age").sum()

    senior_count = (df_prep["Age_Group"] == "Senior").sum()

    # ---------------------------------
    # Tabel Hasil Feature Engineering
    # ---------------------------------

    # ---------------------------------
    # Tabel Feature 1
    # ---------------------------------

    feature1_table = (
        df_prep[
            ["Annual Income (k$)", "Spending Score (1-100)", "Spending_Income_Ratio"]
        ]
        .head(10)
        .to_html(classes="table table-bordered table-striped", index=False)
    )

    # ---------------------------------
    # Tabel Feature 2
    # ---------------------------------

    feature2_table = (
        df_prep[["Age", "Age_Group"]]
        .head(10)
        .to_html(classes="table table-bordered table-striped", index=False)
    )

    # ---------------------------------
    # Distribusi Age Group
    # ---------------------------------

    age_group_table = df_prep["Age_Group"].value_counts().reset_index()

    age_group_table.columns = ["Age Group", "Jumlah Pelanggan"]

    age_group_table = age_group_table.to_html(
        classes="table table-bordered table-striped", index=False
    )

    # ---------------------------------
    # Visualisasi Age Group
    # ---------------------------------

    plt.figure(figsize=(7, 5))

    sns.countplot(x="Age_Group", data=df_prep)

    plt.title("Distribusi Age Group")

    plt.xlabel("Kelompok Umur")
    plt.ylabel("Jumlah Pelanggan")

    plt.savefig("static/plots/age_group.png", bbox_inches="tight")

    plt.close()

    # =====================
    # UNSUPERVISED LEARNING
    # =====================

    # Menggunakan fitur Income dan Spending
    # karena paling sering digunakan untuk segmentasi pelanggan

    cluster_data = df_prep[["Annual Income (k$)", "Spending Score (1-100)"]]

    # =====================
    # GRID SEARCH K-MEANS
    # =====================
    grid_results = []

    for k in [2, 3, 4, 5, 6, 7, 8]:

        model = KMeans(n_clusters=k, random_state=42)

        labels = model.fit_predict(cluster_data)

        silhouette = round(silhouette_score(cluster_data, labels), 4)

        dbi = round(davies_bouldin_score(cluster_data, labels), 4)

        ch = round(calinski_harabasz_score(cluster_data, labels), 4)

        grid_results.append([k, silhouette, dbi, ch])

    grid_search_df = pd.DataFrame(
        grid_results,
        columns=[
            "n_clusters",
            "Silhouette Score",
            "Davies-Bouldin Index",
            "Calinski-Harabasz Score",
        ],
    )

    best_k = grid_search_df.loc[grid_search_df["Silhouette Score"].idxmax()]

    kmeans_grid_table = grid_search_df.to_html(
        classes="table table-bordered table-striped", index=False
    )

    # =====================
    # K-MEANS CLUSTERING
    # =====================
    kmeans = KMeans(n_clusters=int(best_k["n_clusters"]), random_state=42)

    df_prep["KMeans_Cluster"] = kmeans.fit_predict(cluster_data)

    # =====================
    # EVALUASI K-MEANS
    # =====================
    kmeans_silhouette = round(
        silhouette_score(cluster_data, df_prep["KMeans_Cluster"]), 4
    )

    kmeans_dbi = round(davies_bouldin_score(cluster_data, df_prep["KMeans_Cluster"]), 4)

    kmeans_ch = round(
        calinski_harabasz_score(cluster_data, df_prep["KMeans_Cluster"]), 4
    )

    # Tabel hasil cluster K-Means
    kmeans_table = (
        df_prep[["Annual Income (k$)", "Spending Score (1-100)", "KMeans_Cluster"]]
        .head(10)
        .to_html(classes="table table-bordered table-striped", index=False)
    )

    # Visualisasi K-Means
    plt.figure(figsize=(8, 6))

    sns.scatterplot(
        data=df_prep,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        hue="KMeans_Cluster",
        palette="Set1",
    )

    plt.title("K-Means Clustering")

    plt.savefig("static/plots/kmeans.png", bbox_inches="tight")

    plt.close()

    # =====================
    # GRID SEARCH AGGLOMERATIVE
    # =====================
    agglo_grid_results = []

    for k in [2, 3, 4, 5, 6, 7, 8]:

        model = AgglomerativeClustering(n_clusters=k)

        labels = model.fit_predict(cluster_data)

        silhouette = round(silhouette_score(cluster_data, labels), 4)

        dbi = round(davies_bouldin_score(cluster_data, labels), 4)

        ch = round(calinski_harabasz_score(cluster_data, labels), 4)

        agglo_grid_results.append([k, silhouette, dbi, ch])

    agglo_grid_df = pd.DataFrame(
        agglo_grid_results,
        columns=[
            "n_clusters",
            "Silhouette Score",
            "Davies-Bouldin Index",
            "Calinski-Harabasz Score",
        ],
    )

    best_agglo = agglo_grid_df.loc[agglo_grid_df["Silhouette Score"].idxmax()]

    agglo_grid_table = agglo_grid_df.to_html(
        classes="table table-bordered table-striped", index=False
    )

    # =====================
    # AGGLOMERATIVE
    # =====================
    agglo = AgglomerativeClustering(n_clusters=int(best_agglo["n_clusters"]))

    df_prep["Agglomerative_Cluster"] = agglo.fit_predict(cluster_data)

    # =====================
    # EVALUASI AGGLOMERATIVE
    # =====================
    agglo_silhouette = round(
        silhouette_score(cluster_data, df_prep["Agglomerative_Cluster"]), 4
    )

    agglo_dbi = round(
        davies_bouldin_score(cluster_data, df_prep["Agglomerative_Cluster"]), 4
    )

    agglo_ch = round(
        calinski_harabasz_score(cluster_data, df_prep["Agglomerative_Cluster"]), 4
    )

    # Tabel hasil cluster Agglomerative
    agglo_table = (
        df_prep[
            ["Annual Income (k$)", "Spending Score (1-100)", "Agglomerative_Cluster"]
        ]
        .head(10)
        .to_html(classes="table table-bordered table-striped", index=False)
    )

    # Visualisasi Agglomerative
    plt.figure(figsize=(8, 6))

    sns.scatterplot(
        data=df_prep,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        hue="Agglomerative_Cluster",
        palette="Set2",
    )

    plt.title("Agglomerative Clustering")

    plt.savefig("static/plots/agglomerative.png", bbox_inches="tight")

    plt.close()

    # =====================
    # PERBANDINGAN
    # =====================
    cluster_comparison = pd.DataFrame(
        {
            "Metode": ["K-Means", "Agglomerative"],
            # "Jumlah Cluster": [5, 5],
            "Jumlah Cluster": [
                int(best_k["n_clusters"]),
                int(best_agglo["n_clusters"]),
            ],
            "Silhouette Score": [kmeans_silhouette, agglo_silhouette],
            "Davies-Bouldin Index": [kmeans_dbi, agglo_dbi],
            "Calinski-Harabasz Score": [kmeans_ch, agglo_ch],
        }
    )

    cluster_comparison = cluster_comparison.to_html(
        classes="table table-bordered table-striped", index=False
    )

    # =====================
    # MODEL TERBAIK
    # =====================
    if (
        kmeans_silhouette > agglo_silhouette
        and kmeans_dbi < agglo_dbi
        and kmeans_ch > agglo_ch
    ):
        best_model = "K-Means"

    elif (
        agglo_silhouette > kmeans_silhouette
        and agglo_dbi < kmeans_dbi
        and agglo_ch > kmeans_ch
    ):
        best_model = "Agglomerative"

    else:
        best_model = "Perlu Analisis Lanjutan"


    # =====================
    # INTERPRETASI BISNIS
    # =====================
    # Gunakan model terbaik
    if best_model == "K-Means":
        cluster_col = "KMeans_Cluster"
    else:
        cluster_col = "Agglomerative_Cluster"

    # Ringkasan cluster
    cluster_summary = (
        df_prep.groupby(cluster_col)
        .agg(
            Jumlah_Pelanggan=("CustomerID", "count"),
            Rata_Age=("Age", "mean"),
            Rata_Income=("Annual Income (k$)", "mean"),
            Rata_Spending=("Spending Score (1-100)", "mean"),
        )
        .round(2)
    )

    cluster_summary_table = cluster_summary.to_html(
        classes="table table-bordered table-striped"
    )

    # Karakteristik cluster
    cluster_descriptions = []

    for cluster_id, row in cluster_summary.iterrows():

        income = row["Rata_Income"]
        spending = row["Rata_Spending"]

        # menentukan karakteristik

        if income >= 70 and spending >= 70:
            karakteristik = "Pendapatan tinggi dan pengeluaran tinggi"
            rekomendasi = "Prioritaskan program loyalitas dan promosi premium"

        elif income >= 70 and spending < 40:
            karakteristik = "Pendapatan tinggi tetapi pengeluaran rendah"
            rekomendasi = "Berikan diskon khusus dan promosi personal"

        elif income < 40 and spending >= 70:
            karakteristik = "Pendapatan rendah namun pengeluaran tinggi"
            rekomendasi = "Tawarkan produk terjangkau dan promo bundling"

        elif income < 40 and spending < 40:
            karakteristik = "Pendapatan rendah dan pengeluaran rendah"
            rekomendasi = "Fokus pada produk ekonomis"

        else:
            karakteristik = "Pendapatan dan pengeluaran sedang"
            rekomendasi = "Pertahankan engagement melalui promosi rutin"

        cluster_descriptions.append(
            {
                "Cluster": int(cluster_id),
                "Karakteristik": karakteristik,
                "Rekomendasi": rekomendasi,
            }
        )

    cluster_description_df = pd.DataFrame(cluster_descriptions)

    cluster_description_table = cluster_description_df.to_html(
        classes="table table-bordered table-striped",
        index=False
    )

    return render_template(
        "result.html",
        total_rows=total_rows,
        total_cols=total_cols,
        missing_values=missing_values,
        duplicates=duplicates,
        avg_age=avg_age,
        avg_income=avg_income,
        avg_spending=avg_spending,
        stats_table=stats_table,
        corr=corr,
        # preprocessing
        missing_before=missing_before,
        missing_after=missing_after,
        duplicate_before=duplicate_before,
        duplicate_after=duplicate_after,
        encoding_table=encoding_table,
        normalization_table=normalization_table,
        standardization_table=standardization_table,
        comparison_table=comparison_table,
        # feature engginering
        feature1_table=feature1_table,
        feature2_table=feature2_table,
        age_group_table=age_group_table,
        avg_ratio=avg_ratio,
        young_count=young_count,
        adult_count=adult_count,
        middle_count=middle_count,
        senior_count=senior_count,
        # unsupervised learning
        kmeans_silhouette=kmeans_silhouette,
        kmeans_dbi=kmeans_dbi,
        kmeans_ch=kmeans_ch,
        agglo_silhouette=agglo_silhouette,
        agglo_dbi=agglo_dbi,
        agglo_ch=agglo_ch,
        best_model=best_model,
        kmeans_table=kmeans_table,
        agglo_table=agglo_table,
        cluster_comparison=cluster_comparison,
        # grid search
        kmeans_grid_table=kmeans_grid_table,
        best_k=int(best_k["n_clusters"]),
        best_silhouette=round(best_k["Silhouette Score"], 4),
        best_dbi=round(best_k["Davies-Bouldin Index"], 4),
        best_ch=round(best_k["Calinski-Harabasz Score"], 4),
        agglo_grid_table=agglo_grid_table,
        best_agglo_k=int(best_agglo["n_clusters"]),
        best_agglo_silhouette=round(best_agglo["Silhouette Score"], 4),
        best_agglo_dbi=round(best_agglo["Davies-Bouldin Index"], 4),
        best_agglo_ch=round(best_agglo["Calinski-Harabasz Score"], 4),
        # interpretasi bisnis
        cluster_summary_table=cluster_summary_table,
        cluster_description_table=cluster_description_table,
    )


if __name__ == "__main__":
    app.run(debug=True)
