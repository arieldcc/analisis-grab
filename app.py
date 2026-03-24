import json
import math
import re
import sqlite3
import threading
import traceback
import uuid
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from catboost import CatBoostClassifier
from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    url_for,
)
from matplotlib.colors import ListedColormap
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from werkzeug.utils import secure_filename
from wordcloud import WordCloud


app = Flask(__name__)
app.secret_key = "ulasan-grab-secret"

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
RESOURCE_DIR = BASE_DIR / "resources"
JOB_DIR = BASE_DIR / "job_data"
MODEL_DIR = BASE_DIR / "models"
DB_PATH = BASE_DIR / "ulasan_grab.db"
for folder in [UPLOAD_DIR, RESOURCE_DIR, JOB_DIR, MODEL_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

stemmer = StemmerFactory().create_stemmer()
stopword_factory = StopWordRemoverFactory()
STOPWORDS = set(stopword_factory.get_stop_words())

NORMALIZATION_DICT = {
    "gak": "tidak",
    "ga": "tidak",
    "nggak": "tidak",
    "tdk": "tidak",
    "tak": "tidak",
    "klo": "kalau",
    "kl": "kalau",
    "kalo": "kalau",
    "aja": "saja",
    "dr": "dari",
    "dgn": "dengan",
    "yg": "yang",
    "utk": "untuk",
    "bgt": "banget",
    "bgtt": "banget",
    "bgtu": "begitu",
    "sdh": "sudah",
    "udh": "sudah",
    "blm": "belum",
    "sm": "sama",
    "krn": "karena",
    "jg": "juga",
    "drivernya": "driver",
    "apk": "aplikasi",
    "gajelas": "tidak jelas",
    "makasih": "terima kasih",
    "mkasih": "terima kasih",
    "mantul": "mantap",
    "tp": "tapi",
    "hrs": "harus",
    "bnyk": "banyak",
    "krg": "kurang",
    "dapet": "dapat",
    "dpt": "dapat",
}

PIPELINE_STEPS = [
    ("load", "Memuat Dataset Database"),
    ("preprocess", "Preprocessing"),
    ("label", "Pelabelan Sentimen"),
    ("tfidf", "Ekstraksi Fitur TF-IDF"),
    ("model", "Tuning dan Retrain CatBoost"),
    ("evaluation", "Evaluasi Model"),
    ("visual", "Visualisasi dan Ringkasan"),
]

SENTIMENT_ORDER = ["Positif", "Netral", "Negatif"]
JOBS = {}
JOBS_LOCK = threading.Lock()


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def db_connect():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def init_db():
    with db_connect() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS dataset_entries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                score INTEGER NOT NULL,
                sentiment TEXT NOT NULL,
                source TEXT NOT NULL,
                batch_name TEXT,
                created_at TEXT NOT NULL,
                UNIQUE(content, score)
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS training_runs (
                job_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                finished_at TEXT,
                status TEXT NOT NULL,
                dataset_count INTEGER DEFAULT 0,
                preprocessing_steps TEXT,
                max_features INTEGER,
                ngram_max INTEGER,
                tuning_used INTEGER DEFAULT 0,
                best_params TEXT,
                metrics TEXT,
                summary_path TEXT,
                model_path TEXT,
                error TEXT
            )
            """
        )


def reconcile_orphaned_training_runs():
    interrupted_message = "Komputasi sebelumnya terhenti sebelum selesai."
    with db_connect() as connection:
        connection.execute(
            """
            UPDATE training_runs
            SET status = 'failed',
                finished_at = COALESCE(finished_at, ?),
                error = COALESCE(error, ?)
            WHERE status = 'running'
            """,
            (now_str(), interrupted_message),
        )


def rows_to_dicts(rows):
    return [dict(row) for row in rows]


def to_json_ready(value):
    if isinstance(value, dict):
        return {str(key): to_json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_json_ready(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def json_dumps(data):
    return json.dumps(to_json_ready(data), ensure_ascii=False)


def json_loads(raw_value, default=None):
    if not raw_value:
        return default
    return json.loads(raw_value)


def init_job(job_id):
    with JOBS_LOCK:
        JOBS[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "progress": 0,
            "created_at": now_str(),
            "updated_at": now_str(),
            "message": "Job dibuat",
            "error": None,
            "result_ready": False,
            "result_url": None,
            "steps": [
                {"key": key, "label": label, "status": "pending", "detail": ""}
                for key, label in PIPELINE_STEPS
            ],
            "logs": [{"time": now_str(), "message": "Permintaan training sudah diterima"}],
            "summary": {},
        }


def get_job(job_id):
    with JOBS_LOCK:
        return JOBS.get(job_id)


def update_job(job_id, **kwargs):
    with JOBS_LOCK:
        job = JOBS[job_id]
        job.update(kwargs)
        job["updated_at"] = now_str()


def append_log(job_id, message):
    with JOBS_LOCK:
        job = JOBS[job_id]
        job["logs"].append({"time": now_str(), "message": message})
        job["message"] = message
        job["updated_at"] = now_str()


def update_step(job_id, key, status, detail="", progress=None):
    with JOBS_LOCK:
        job = JOBS[job_id]
        for step in job["steps"]:
            if step["key"] == key:
                step["status"] = status
                if detail:
                    step["detail"] = detail
                break
        if progress is not None:
            job["progress"] = progress
        job["updated_at"] = now_str()


def finish_job(job_id, summary):
    update_job(
        job_id,
        status="completed",
        progress=100,
        result_ready=True,
        result_url=f"/hasil?job_id={job_id}",
        summary=summary,
    )


def fail_job(job_id, message):
    update_job(job_id, status="failed", error=message, message=message)
    with JOBS_LOCK:
        for step in JOBS[job_id]["steps"]:
            if step["status"] == "running":
                step["status"] = "failed"
                step["detail"] = message
                break


def create_training_run(job_id, config, dataset_count):
    with db_connect() as connection:
        connection.execute(
            """
            INSERT INTO training_runs (
                job_id, created_at, status, dataset_count, preprocessing_steps,
                max_features, ngram_max, tuning_used
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                job_id,
                now_str(),
                "queued",
                dataset_count,
                json_dumps(config["preprocessing_steps"]),
                config["max_features"],
                config["ngram_max"],
                int(config["enable_tuning"]),
            ),
        )


def update_training_run(job_id, **kwargs):
    if not kwargs:
        return
    columns = ", ".join(f"{key} = ?" for key in kwargs.keys())
    values = list(kwargs.values()) + [job_id]
    with db_connect() as connection:
        connection.execute(f"UPDATE training_runs SET {columns} WHERE job_id = ?", values)


def clean_text(text):
    return str(text or "").replace("\r", " ").replace("\n", " ").strip()


def cleanse_text(text):
    text = clean_text(text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[@#]\w+", " ", text)
    text = re.sub(r"[^0-9A-Za-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_text(text):
    words = clean_text(text).split()
    return " ".join(NORMALIZATION_DICT.get(word, word) for word in words)


def tokenize_text(text):
    return [token for token in clean_text(text).split() if token]


def remove_stopwords(tokens):
    return [token for token in tokens if token not in STOPWORDS]


@lru_cache(maxsize=50000)
def stem_token(token):
    return stemmer.stem(token)


def stem_tokens(tokens):
    return [stem_token(token) for token in tokens]


def stem_token_sequences(token_series):
    unique_tokens = sorted({token for tokens in token_series for token in tokens})
    stem_map = {token: stem_token(token) for token in unique_tokens}
    return token_series.apply(lambda tokens: [stem_map[token] for token in tokens])


def label_from_score(score):
    if pd.isna(score):
        return np.nan
    try:
        score = int(float(score))
    except (TypeError, ValueError):
        return np.nan
    if score <= 2:
        return "Negatif"
    if score == 3:
        return "Netral"
    if score >= 4:
        return "Positif"
    return np.nan


def preprocess_single_text(text, selected_steps):
    content = clean_text(text)
    tokens = None

    if "cleansing" in selected_steps:
        content = cleanse_text(content)
    if "casefold" in selected_steps:
        content = content.lower()
    if "normalization" in selected_steps:
        content = normalize_text(content)
    if "tokenize" in selected_steps:
        tokens = tokenize_text(content)
    if "stopword" in selected_steps:
        if tokens is None:
            tokens = tokenize_text(content)
        tokens = remove_stopwords(tokens)
        content = " ".join(tokens)
    if "stemming" in selected_steps:
        if tokens is None:
            tokens = tokenize_text(content)
        tokens = stem_tokens(tokens)
        content = " ".join(tokens)

    return re.sub(r"\s+", " ", content).strip()


def parse_float_list(raw_value, fallback):
    if not raw_value.strip():
        return fallback
    return [float(item.strip()) for item in raw_value.split(",") if item.strip()]


def parse_int_list(raw_value, fallback):
    if not raw_value.strip():
        return fallback
    return [int(item.strip()) for item in raw_value.split(",") if item.strip()]


def save_plot(fig, path):
    fig.savefig(path, bbox_inches="tight", dpi=105)
    plt.close(fig)


def create_empty_visual(output_path, title, message):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.axis("off")
    ax.text(0.5, 0.62, title, ha="center", va="center", fontsize=15, fontweight="bold")
    ax.text(0.5, 0.42, message, ha="center", va="center", fontsize=12)
    save_plot(fig, output_path)


def make_wordcloud(series, title, output_path):
    text = " ".join(series.fillna("").astype(str).tolist()).strip()
    if not text:
        fig, ax = plt.subplots(figsize=(7.5, 3.8))
        ax.axis("off")
        ax.text(0.5, 0.5, f"Tidak ada data untuk {title}", ha="center", va="center", fontsize=13)
        save_plot(fig, output_path)
        return
    cloud = WordCloud(width=900, height=450, background_color="white", collocations=False).generate(text)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.imshow(cloud, interpolation="bilinear")
    ax.set_title(title)
    ax.axis("off")
    save_plot(fig, output_path)


def build_stage_frame(df):
    frame = df.copy()
    for column in frame.columns:
        if frame[column].apply(lambda value: isinstance(value, list)).any():
            frame[column] = frame[column].apply(lambda items: ", ".join(items) if isinstance(items, list) else items)
    return frame.fillna("")


def stage_to_html(df):
    return build_stage_frame(df).head(20).to_html(
        classes="table table-hover table-sm align-middle mb-0",
        index=False,
        border=0,
    )


def build_metrics_table(metrics_dict):
    return pd.DataFrame(
        [{"Metrik": key, "Nilai": round(value, 4)} for key, value in metrics_dict.items()]
    ).to_html(classes="table table-striped table-sm mb-0", index=False, border=0)


def build_matrix_annotations(values, decimals=0):
    if values.size == 0:
        return np.empty_like(values, dtype=object)
    if decimals == 0:
        return np.vectorize(lambda item: str(int(round(float(item)))))(values)
    return np.vectorize(lambda item: f"{float(item):.{decimals}f}")(values)


def save_matrix_visual(row_labels, col_labels, values, annotations, title, output_path, cmap):
    if not row_labels or not col_labels or values.size == 0:
        create_empty_visual(output_path, title, "Data visualisasi belum tersedia.")
        return

    row_count = len(row_labels)
    col_count = len(col_labels)
    no_values = np.arange(1, row_count + 1, dtype=float).reshape(-1, 1)
    no_annotations = np.arange(1, row_count + 1).astype(str).reshape(-1, 1)
    terms_values = np.zeros((row_count, 1))
    terms_annotations = np.asarray(row_labels, dtype=object).reshape(-1, 1)

    fig = plt.figure(figsize=(max(12, 3.8 + (col_count * 1.05)), max(4.4, 1.6 + (row_count * 0.58))))
    grid = fig.add_gridspec(1, 3, width_ratios=[0.8, 2.8, max(4.2, col_count * 0.92)], wspace=0.02)
    ax_no = fig.add_subplot(grid[0, 0])
    ax_terms = fig.add_subplot(grid[0, 1])
    ax_values = fig.add_subplot(grid[0, 2])

    common_options = {
        "linewidths": 0.5,
        "linecolor": "#e5e7eb",
        "yticklabels": False,
        "cbar": False,
    }

    sns.heatmap(
        no_values,
        annot=no_annotations,
        fmt="",
        cmap="YlGnBu",
        xticklabels=["No"],
        ax=ax_no,
        annot_kws={"fontsize": 10, "fontweight": "bold"},
        **common_options,
    )
    sns.heatmap(
        terms_values,
        annot=terms_annotations,
        fmt="",
        cmap=ListedColormap(["#f8fafc"]),
        xticklabels=["Terms"],
        ax=ax_terms,
        annot_kws={"fontsize": 11, "color": "#1f2937"},
        **common_options,
    )
    sns.heatmap(
        values,
        annot=annotations,
        fmt="",
        cmap=cmap,
        xticklabels=col_labels,
        ax=ax_values,
        annot_kws={"fontsize": 10},
        **common_options,
    )

    for axis in [ax_no, ax_terms, ax_values]:
        axis.tick_params(axis="x", top=True, bottom=False, labeltop=True, labelbottom=False, length=0, pad=8)
        axis.set_xlabel("")
        axis.set_ylabel("")

    fig.suptitle(title, fontsize=16, fontweight="bold", y=1.02)
    save_plot(fig, output_path)


def save_text_report_visual(report_text, title, output_path):
    cleaned_text = (report_text or "").strip()
    if not cleaned_text:
        create_empty_visual(output_path, title, "Ringkasan evaluasi belum tersedia.")
        return

    lines = cleaned_text.splitlines()
    longest_line = max(len(line) for line in lines) if lines else 0
    fig_width = max(10, min(18, 2.6 + (longest_line * 0.12)))
    fig_height = max(3.8, 1.6 + (len(lines) * 0.52))
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis("off")
    ax.text(0.01, 0.98, title, transform=ax.transAxes, fontsize=16, fontweight="bold", va="top")
    ax.text(
        0.01,
        0.88,
        cleaned_text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=12,
        family="monospace",
    )
    save_plot(fig, output_path)


def select_tfidf_visual_subset(count_matrix, tfidf_matrix, terms, tfidf_total, document_frequency, idf_values, doc_limit=10, term_limit=12):
    if count_matrix.shape[0] == 0 or len(terms) == 0:
        return None

    doc_count = min(doc_limit, count_matrix.shape[0])
    selected_doc_slice = slice(0, doc_count)
    count_subset_source = count_matrix[selected_doc_slice]
    doc_term_counts = np.asarray(count_subset_source.sum(axis=0)).ravel()

    ranked_indices = [int(index) for index in np.argsort(doc_term_counts)[::-1] if doc_term_counts[index] > 0]
    if len(ranked_indices) < term_limit:
        for index in np.argsort(tfidf_total)[::-1]:
            index = int(index)
            if index not in ranked_indices:
                ranked_indices.append(index)
            if len(ranked_indices) >= term_limit:
                break

    term_indices = np.asarray(ranked_indices[: min(term_limit, len(ranked_indices))], dtype=int)
    if term_indices.size == 0:
        return None

    doc_labels = [f"D{position}" for position in range(1, doc_count + 1)]
    selected_terms = terms[term_indices].tolist()
    count_values = count_subset_source[:, term_indices].toarray().T.astype(float)
    document_lengths = np.asarray(count_subset_source.sum(axis=1)).ravel().astype(float)
    document_lengths = np.where(document_lengths == 0, 1.0, document_lengths)
    tf_normalized_values = count_values / document_lengths
    tfidf_values_subset = tfidf_matrix[selected_doc_slice][:, term_indices].toarray().T.astype(float)
    df_idf_values = np.column_stack(
        [
            document_frequency[term_indices].astype(float),
            idf_values[term_indices].astype(float),
        ]
    )

    return {
        "doc_labels": doc_labels,
        "selected_terms": selected_terms,
        "count_values": count_values,
        "tf_normalized_values": tf_normalized_values,
        "tfidf_values": tfidf_values_subset,
        "df_idf_values": df_idf_values,
    }


def safe_cv_folds(labels):
    counts = labels.value_counts()
    if counts.empty:
        return 0
    return min(3, int(counts.min()))


def compute_class_weight_map(labels):
    counts = labels.value_counts()
    total = counts.sum()
    class_total = len(counts)
    if total == 0 or class_total == 0:
        return {}
    return {
        label: round(float(total / (class_total * count)), 6)
        for label, count in counts.items()
        if count > 0
    }


def build_sample_weights(labels, weight_map):
    return labels.map(lambda label: weight_map.get(label, 1.0)).astype(float).to_numpy()


def oversample_training_data(X_train, y_train, random_state=42):
    y_series = pd.Series(y_train).reset_index(drop=True)
    counts = y_series.value_counts()
    if counts.empty or counts.nunique() == 1:
        return X_train, y_series, False, counts.to_dict(), counts.to_dict()

    target_count = int(counts.max())
    balanced_indices = []
    rng = np.random.default_rng(random_state)

    for label in counts.index:
        indices = np.flatnonzero(y_series.to_numpy() == label)
        if len(indices) == 0:
            continue
        if len(indices) < target_count:
            extra_indices = rng.choice(indices, size=target_count - len(indices), replace=True)
            label_indices = np.concatenate([indices, extra_indices])
        else:
            label_indices = indices
        balanced_indices.append(label_indices)

    if not balanced_indices:
        return X_train, y_series, False, counts.to_dict(), counts.to_dict()

    balanced_indices = np.concatenate(balanced_indices)
    rng.shuffle(balanced_indices)
    X_balanced = X_train[balanced_indices]
    y_balanced = y_series.iloc[balanced_indices].reset_index(drop=True)
    balanced_counts = y_balanced.value_counts().to_dict()
    applied = counts.nunique() > 1 and counts.min() < counts.max()
    return X_balanced, y_balanced, applied, counts.to_dict(), balanced_counts


def detect_comment_column(columns):
    candidates = ["content", "comment", "komentar", "review", "ulasan", "text"]
    lowered = {column.lower(): column for column in columns}
    for candidate in candidates:
        if candidate in lowered:
            return lowered[candidate]
    return columns[0]


def detect_score_column(columns):
    candidates = ["score", "rating", "ratings", "star", "stars", "nilai"]
    lowered = {column.lower(): column for column in columns}
    for candidate in candidates:
        if candidate in lowered:
            return lowered[candidate]
    return None


def read_dataset(file_path):
    if file_path.suffix.lower() == ".csv":
        return pd.read_csv(file_path)
    return pd.read_excel(file_path)


def insert_dataset_rows(rows, source, batch_name=None):
    inserted = 0
    duplicates = 0
    invalid = 0
    timestamp = now_str()

    with db_connect() as connection:
        for row in rows:
            content = clean_text(row.get("content"))
            score = row.get("score")
            try:
                score = int(float(score))
            except (TypeError, ValueError):
                invalid += 1
                continue

            sentiment = label_from_score(score)
            if not content or pd.isna(sentiment) or score < 1 or score > 5:
                invalid += 1
                continue

            try:
                connection.execute(
                    """
                    INSERT INTO dataset_entries (content, score, sentiment, source, batch_name, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (content, score, sentiment, source, batch_name, timestamp),
                )
                inserted += 1
            except sqlite3.IntegrityError:
                duplicates += 1

    return {"inserted": inserted, "duplicates": duplicates, "invalid": invalid}


def clear_dataset():
    with db_connect() as connection:
        count = connection.execute("SELECT COUNT(*) FROM dataset_entries").fetchone()[0]
        connection.execute("DELETE FROM dataset_entries")
    return count


def get_dashboard_stats():
    with db_connect() as connection:
        total = connection.execute("SELECT COUNT(*) FROM dataset_entries").fetchone()[0]
        counts = {label: 0 for label in SENTIMENT_ORDER}
        for row in connection.execute(
            "SELECT sentiment, COUNT(*) AS total FROM dataset_entries GROUP BY sentiment"
        ).fetchall():
            counts[row["sentiment"]] = row["total"]
        latest_run = connection.execute(
            "SELECT * FROM training_runs WHERE status = 'completed' ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
    return {
        "dataset_total": total,
        "label_counts": counts,
        "latest_run": parse_run_row(latest_run) if latest_run else None,
    }


def get_recent_dataset(limit=20):
    with db_connect() as connection:
        rows = connection.execute(
            """
            SELECT id, content, score, sentiment, source, created_at
            FROM dataset_entries
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return rows_to_dicts(rows)


def load_dataset_for_training():
    with db_connect() as connection:
        rows = connection.execute(
            """
            SELECT id, content, score, sentiment, source, created_at
            FROM dataset_entries
            ORDER BY id ASC
            """
        ).fetchall()
    return pd.DataFrame(rows_to_dicts(rows))


def list_training_runs():
    with db_connect() as connection:
        rows = connection.execute(
            "SELECT * FROM training_runs ORDER BY created_at DESC LIMIT 50"
        ).fetchall()
    return [parse_run_row(row) for row in rows]


def get_training_run(job_id):
    with db_connect() as connection:
        row = connection.execute(
            "SELECT * FROM training_runs WHERE job_id = ?",
            (job_id,),
        ).fetchone()
    return parse_run_row(row) if row else None


def get_latest_completed_run():
    with db_connect() as connection:
        row = connection.execute(
            "SELECT * FROM training_runs WHERE status = 'completed' ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
    return parse_run_row(row) if row else None


def parse_run_row(row):
    if not row:
        return None
    parsed = dict(row)
    parsed["preprocessing_steps"] = json_loads(parsed.get("preprocessing_steps"), [])
    parsed["best_params"] = json_loads(parsed.get("best_params"), {})
    parsed["metrics"] = json_loads(parsed.get("metrics"), {})
    parsed["tuning_used"] = bool(parsed.get("tuning_used"))
    return parsed


def load_summary(summary_path):
    if not summary_path:
        return None
    path = Path(summary_path)
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def delete_training_run(job_id):
    run = get_training_run(job_id)
    if not run:
        return False, "Arsip analisis tidak tersedia."
    if run["status"] == "running":
        return False, "Arsip analisis dengan status komputasi aktif tidak dapat dihapus."

    file_candidates = []
    for key in ["summary_path", "model_path"]:
        file_path = run.get(key)
        if file_path:
            file_candidates.append(Path(file_path))

    resource_dir = RESOURCE_DIR / job_id

    with db_connect() as connection:
        connection.execute("DELETE FROM training_runs WHERE job_id = ?", (job_id,))

    for path in file_candidates:
        if path.exists():
            path.unlink()

    if resource_dir.exists():
        for child in resource_dir.iterdir():
            if child.is_file():
                child.unlink()
        resource_dir.rmdir()

    with JOBS_LOCK:
        JOBS.pop(job_id, None)

    return True, "Arsip analisis telah dihapus."


def apply_preprocessing_pipeline(df, selected_steps, job_id):
    working_df = df[["row_id", "source", "content", "score"]].copy()
    stage_tables = [{"title": "Data Asli", "key": "raw", "html": stage_to_html(working_df)}]
    total_steps = max(len(selected_steps), 1)
    progress_marks = np.linspace(20, 35, total_steps).tolist()
    progress_index = 0

    if "cleansing" in selected_steps:
        working_df["content"] = working_df["content"].apply(cleanse_text)
        stage_tables.append({"title": "Cleansing", "key": "cleansing", "html": stage_to_html(working_df)})
        append_log(job_id, "Cleansing selesai")
        update_step(job_id, "preprocess", "running", "Cleansing selesai", progress=int(progress_marks[progress_index]))
        progress_index += 1

    if "casefold" in selected_steps:
        working_df["content"] = working_df["content"].str.lower()
        stage_tables.append({"title": "Case Folding", "key": "casefold", "html": stage_to_html(working_df)})
        append_log(job_id, "Case folding selesai")
        update_step(job_id, "preprocess", "running", "Case folding selesai", progress=int(progress_marks[progress_index]))
        progress_index += 1

    if "normalization" in selected_steps:
        working_df["content"] = working_df["content"].apply(normalize_text)
        stage_tables.append({"title": "Normalisasi", "key": "normalization", "html": stage_to_html(working_df)})
        append_log(job_id, "Normalisasi selesai")
        update_step(job_id, "preprocess", "running", "Normalisasi selesai", progress=int(progress_marks[progress_index]))
        progress_index += 1

    if "tokenize" in selected_steps:
        working_df["tokens"] = working_df["content"].apply(tokenize_text)
        stage_tables.append(
            {
                "title": "Tokenizing",
                "key": "tokenize",
                "html": stage_to_html(working_df[["row_id", "source", "content", "tokens", "score"]]),
            }
        )
        append_log(job_id, "Tokenizing selesai")
        update_step(job_id, "preprocess", "running", "Tokenizing selesai", progress=int(progress_marks[progress_index]))
        progress_index += 1

    if "stopword" in selected_steps:
        if "tokens" not in working_df.columns:
            working_df["tokens"] = working_df["content"].apply(tokenize_text)
        working_df["tokens"] = working_df["tokens"].apply(remove_stopwords)
        working_df["content"] = working_df["tokens"].apply(lambda tokens: " ".join(tokens))
        stage_tables.append(
            {
                "title": "Stopword Removal",
                "key": "stopword",
                "html": stage_to_html(working_df[["row_id", "source", "content", "tokens", "score"]]),
            }
        )
        append_log(job_id, "Stopword removal selesai")
        update_step(job_id, "preprocess", "running", "Stopword removal selesai", progress=int(progress_marks[progress_index]))
        progress_index += 1

    if "stemming" in selected_steps:
        if "tokens" not in working_df.columns:
            working_df["tokens"] = working_df["content"].apply(tokenize_text)
        update_step(job_id, "preprocess", "running", "Stemming", progress=34)
        append_log(job_id, "Stemming")
        working_df["tokens"] = stem_token_sequences(working_df["tokens"])
        working_df["content"] = working_df["tokens"].apply(lambda tokens: " ".join(tokens))
        stage_tables.append(
            {
                "title": "Stemming",
                "key": "stemming",
                "html": stage_to_html(working_df[["row_id", "source", "content", "tokens", "score"]]),
            }
        )
        append_log(job_id, "Stemming selesai")
        update_step(job_id, "preprocess", "running", "Stemming selesai", progress=int(progress_marks[progress_index]))
        progress_index += 1

    if not selected_steps:
        append_log(job_id, "Tidak ada preprocessing dipilih, data mentah dipakai langsung")
        update_step(job_id, "preprocess", "running", "Tanpa preprocessing", progress=30)

    processed_df = working_df.copy()
    processed_df["content"] = processed_df["content"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    processed_df = processed_df[processed_df["content"] != ""].copy()
    return processed_df, stage_tables


def run_training(job_id, config):
    try:
        update_job(job_id, status="running")
        update_training_run(job_id, status="running")
        job_resource_dir = RESOURCE_DIR / job_id
        job_resource_dir.mkdir(parents=True, exist_ok=True)
        summary_path = JOB_DIR / f"{job_id}.json"
        model_path = MODEL_DIR / f"{job_id}_pipeline.joblib"

        update_step(job_id, "load", "running", "Memuat dataset dari database", progress=5)
        append_log(job_id, "Pemanggilan korpus dari database")

        raw_df = load_dataset_for_training()
        if raw_df.empty:
            raise ValueError("Dataset database belum tersedia.")

        raw_df = raw_df.rename(columns={"id": "row_id"}).copy()
        raw_df["content"] = raw_df["content"].astype(str)
        raw_df["score"] = pd.to_numeric(raw_df["score"], errors="coerce")
        raw_df["source"] = raw_df["source"].fillna("Database")

        update_step(job_id, "load", "done", f"{len(raw_df)} data dimuat dari database", progress=15)
        append_log(job_id, "Tahap memuat dataset selesai")

        update_step(job_id, "preprocess", "running", "Menjalankan preprocessing terpilih", progress=18)
        append_log(job_id, "Tahap preprocessing")
        processed_df, stage_tables = apply_preprocessing_pipeline(raw_df, config["preprocessing_steps"], job_id)
        update_step(job_id, "preprocess", "done", f"{len(processed_df)} data untuk pelabelan", progress=35)

        update_step(job_id, "label", "running", "Pelabelan berdasarkan rating", progress=38)
        append_log(job_id, "Pelabelan sentimen berbasis rating")
        processed_df["sentiment"] = processed_df["score"].apply(label_from_score)
        stage_tables.append(
            {
                "title": "Pelabelan Sentimen",
                "key": "labeling",
                "html": stage_to_html(processed_df[["row_id", "source", "content", "score", "sentiment"]]),
            }
        )

        labeled_df = processed_df.dropna(subset=["sentiment"]).copy()
        unlabeled_count = int(processed_df["sentiment"].isna().sum())
        label_counts = labeled_df["sentiment"].value_counts()
        if labeled_df.empty:
            raise ValueError("Tidak ada data berlabel yang dapat digunakan untuk training.")
        if len(label_counts) < 2:
            raise ValueError("Dataset memerlukan minimal dua kelas sentimen.")

        update_step(
            job_id,
            "label",
            "done",
            f"{len(labeled_df)} data berlabel, {unlabeled_count} data tanpa label dikeluarkan",
            progress=48,
        )
        append_log(job_id, "Tahap pelabelan selesai")

        update_step(job_id, "tfidf", "running", "Membangun fitur TF-IDF", progress=52)
        append_log(job_id, "Membangun representasi numerik TF-IDF")

        tfidf_vectorizer = TfidfVectorizer(
            max_features=config["max_features"],
            ngram_range=(1, config["ngram_max"]),
        )
        X = tfidf_vectorizer.fit_transform(labeled_df["content"])
        y = labeled_df["sentiment"]

        count_vectorizer = CountVectorizer(vocabulary=tfidf_vectorizer.vocabulary_)
        count_matrix = count_vectorizer.fit_transform(labeled_df["content"])
        terms = tfidf_vectorizer.get_feature_names_out()
        term_frequency = np.asarray(count_matrix.sum(axis=0)).ravel()
        document_frequency = np.asarray((count_matrix > 0).sum(axis=0)).ravel()
        tf_normalized = term_frequency / term_frequency.sum() if term_frequency.sum() else term_frequency
        idf_values = tfidf_vectorizer.idf_
        tfidf_total = np.asarray(X.sum(axis=0)).ravel()
        tfidf_df = pd.DataFrame(
            {
                "term": terms,
                "TF": term_frequency,
                "TF Normalisasi": tf_normalized,
                "DF": document_frequency,
                "IDF": idf_values,
                "TF-IDF": tfidf_total,
            }
        ).sort_values(by="TF-IDF", ascending=False)

        top_tfidf_html = (
            tfidf_df.head(25)
            .assign(
                **{
                    "TF Normalisasi": lambda frame: frame["TF Normalisasi"].round(6),
                    "IDF": lambda frame: frame["IDF"].round(6),
                    "TF-IDF": lambda frame: frame["TF-IDF"].round(6),
                }
            )
            .to_html(classes="table table-striped table-sm mb-0", index=False, border=0)
        )

        update_step(job_id, "tfidf", "done", f"{X.shape[1]} fitur TF-IDF terbentuk", progress=60)
        append_log(job_id, "Ekstraksi fitur selesai")

        update_step(job_id, "model", "running", "Pembagian data dan pembentukan model", progress=64)
        append_log(job_id, "Membagi data train dan test")

        stratify_target = y if y.value_counts().min() >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=config["test_size"],
            random_state=42,
            stratify=stratify_target,
        )

        train_distribution_before = y_train.value_counts().reindex(SENTIMENT_ORDER, fill_value=0)
        test_distribution = y_test.value_counts().reindex(SENTIMENT_ORDER, fill_value=0)
        class_weight_map = compute_class_weight_map(y_train)
        sample_weights_train = build_sample_weights(y_train, class_weight_map)

        X_train_balanced, y_train_balanced, oversampling_applied, raw_train_counts, balanced_train_counts = oversample_training_data(
            X_train,
            y_train,
            random_state=42,
        )

        if oversampling_applied:
            append_log(job_id, "Penyeimbangan data latih pada kelas minoritas")
        else:
            append_log(job_id, "Distribusi data latih relatif seragam")

        class_weight_map_balanced = compute_class_weight_map(y_train_balanced)
        sample_weights_balanced = build_sample_weights(y_train_balanced, class_weight_map_balanced)

        param_grid = {
            "depth": config["depth_candidates"],
            "learning_rate": config["learning_rate_candidates"],
            "iterations": config["iteration_candidates"],
            "l2_leaf_reg": config["l2_leaf_reg_candidates"],
        }
        base_params = {
            "loss_function": "MultiClass",
            "eval_metric": "TotalF1",
            "random_seed": 42,
            "verbose": False,
            "allow_writing_files": False,
        }

        tuning_used = bool(config["enable_tuning"])
        best_params = {}
        search_score = None
        cv_folds = safe_cv_folds(y_train_balanced)

        if tuning_used and cv_folds >= 2:
            append_log(job_id, f"GridSearchCV dengan {cv_folds} fold")
            grid = GridSearchCV(
                CatBoostClassifier(**base_params),
                param_grid=param_grid,
                cv=cv_folds,
                n_jobs=-1,
                scoring="f1_macro",
                refit=False,
            )
            grid.fit(X_train_balanced, y_train_balanced, sample_weight=sample_weights_balanced)
            best_params = grid.best_params_
            search_score = float(grid.best_score_)
            append_log(job_id, f"Parameter terpilih: {best_params}")
        else:
            tuning_used = False
            best_params = {
                "depth": config["depth_candidates"][0],
                "learning_rate": config["learning_rate_candidates"][0],
                "iterations": config["iteration_candidates"][0],
                "l2_leaf_reg": config["l2_leaf_reg_candidates"][0],
            }
            append_log(job_id, "Konfigurasi parameter awal")

        append_log(job_id, "Pembentukan CatBoost")
        model = CatBoostClassifier(**base_params, **best_params)
        model.fit(X_train_balanced, y_train_balanced, sample_weight=sample_weights_balanced)

        artifact = {
            "model": model,
            "vectorizer": tfidf_vectorizer,
            "preprocessing_steps": config["preprocessing_steps"],
            "ngram_max": config["ngram_max"],
            "max_features": config["max_features"],
        }
        joblib.dump(artifact, model_path)

        update_step(job_id, "model", "done", "Model tersimpan", progress=76)

        update_step(job_id, "evaluation", "running", "Menghitung metrik evaluasi", progress=80)
        append_log(job_id, "Perhitungan metrik evaluasi")

        predictions = model.predict(X_test).ravel()
        metrics = {
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, average="macro", zero_division=0),
            "Recall": recall_score(y_test, predictions, average="macro", zero_division=0),
            "F1-Score": f1_score(y_test, predictions, average="macro", zero_division=0),
        }
        cm = confusion_matrix(y_test, predictions, labels=SENTIMENT_ORDER)
        report_dict = classification_report(
            y_test,
            predictions,
            labels=SENTIMENT_ORDER,
            output_dict=True,
            zero_division=0,
        )
        report_text = classification_report(
            y_test,
            predictions,
            labels=SENTIMENT_ORDER,
            zero_division=0,
            digits=4,
        )
        report_df = (
            pd.DataFrame(report_dict)
            .transpose()
            .reset_index()
            .rename(columns={"index": "Kelas"})
            .round(4)
        )
        report_html = report_df.to_html(classes="table table-striped table-sm mb-0", index=False, border=0)

        update_step(job_id, "evaluation", "done", "Metrik evaluasi", progress=88)

        update_step(job_id, "visual", "running", "Membuat visualisasi", progress=90)
        append_log(job_id, "Penyusunan visualisasi")

        visual_urls = {}

        class_counts = labeled_df["sentiment"].value_counts().reindex(SENTIMENT_ORDER, fill_value=0)
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(
            x=class_counts.index,
            y=class_counts.values,
            hue=class_counts.index,
            palette=["#10b981", "#f59e0b", "#ef4444"],
            legend=False,
            ax=ax,
        )
        ax.set_title("Pengelompokan Berdasarkan Kelas")
        ax.set_xlabel("Kelas Sentimen")
        ax.set_ylabel("Jumlah Data")
        output = job_resource_dir / "class_distribution.png"
        save_plot(fig, output)
        visual_urls["class_distribution"] = f"/resources/{job_id}/{output.name}"

        for sentiment in SENTIMENT_ORDER:
            output = job_resource_dir / f"wordcloud_{sentiment.lower()}.png"
            make_wordcloud(
                labeled_df.loc[labeled_df["sentiment"] == sentiment, "content"],
                f"Word Cloud {sentiment}",
                output,
            )
            visual_urls[f"wordcloud_{sentiment.lower()}"] = f"/resources/{job_id}/{output.name}"

        raw_lengths = raw_df["content"].astype(str).str.len().mean()
        processed_lengths = processed_df["content"].astype(str).str.len().mean()
        raw_words = raw_df["content"].astype(str).apply(lambda text: len(text.split())).mean()
        processed_words = processed_df["content"].astype(str).apply(lambda text: len(text.split())).mean()
        raw_vocab = len({word for text in raw_df["content"].astype(str) for word in text.lower().split()})
        processed_vocab = len({word for text in processed_df["content"].astype(str) for word in text.lower().split()})
        impact_df = pd.DataFrame(
            {
                "Metrik": ["Rata-rata karakter", "Rata-rata jumlah kata", "Ukuran kosakata"],
                "Sebelum": [raw_lengths, raw_words, raw_vocab],
                "Sesudah": [processed_lengths, processed_words, processed_vocab],
            }
        )
        fig, ax = plt.subplots(figsize=(9, 5))
        impact_plot = impact_df.melt(id_vars="Metrik", var_name="Tahap", value_name="Nilai")
        sns.barplot(data=impact_plot, x="Metrik", y="Nilai", hue="Tahap", palette=["#94a3b8", "#0f766e"], ax=ax)
        ax.set_title("Dampak Preprocessing")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=10)
        output = job_resource_dir / "preprocessing_impact.png"
        save_plot(fig, output)
        visual_urls["preprocessing_impact"] = f"/resources/{job_id}/{output.name}"

        split_df = pd.concat(
            [
                train_distribution_before.rename("Train"),
                pd.Series(balanced_train_counts).reindex(SENTIMENT_ORDER, fill_value=0).rename("Train Balance"),
                test_distribution.rename("Test"),
            ],
            axis=1,
        ).rename_axis("Kelas").reset_index()
        fig, ax = plt.subplots(figsize=(8, 5))
        split_plot = split_df.melt(id_vars="Kelas", var_name="Subset", value_name="Jumlah")
        sns.barplot(data=split_plot, x="Kelas", y="Jumlah", hue="Subset", palette=["#2563eb", "#f97316"], ax=ax)
        ax.set_title("Distribusi Train dan Test")
        output = job_resource_dir / "train_test_distribution.png"
        save_plot(fig, output)
        visual_urls["train_test_distribution"] = f"/resources/{job_id}/{output.name}"

        tfidf_visual_subset = select_tfidf_visual_subset(
            count_matrix=count_matrix,
            tfidf_matrix=X,
            terms=terms,
            tfidf_total=tfidf_total,
            document_frequency=document_frequency,
            idf_values=idf_values,
        )

        output = job_resource_dir / "tf_visual.png"
        if tfidf_visual_subset:
            save_matrix_visual(
                row_labels=tfidf_visual_subset["selected_terms"],
                col_labels=tfidf_visual_subset["doc_labels"],
                values=tfidf_visual_subset["count_values"],
                annotations=build_matrix_annotations(tfidf_visual_subset["count_values"], decimals=0),
                title="Term Frequency (TF)",
                output_path=output,
                cmap="YlOrRd",
            )
        else:
            create_empty_visual(output, "Term Frequency (TF)", "Data term frequency belum tersedia.")
        visual_urls["tf_visual"] = f"/resources/{job_id}/{output.name}"

        output = job_resource_dir / "tf_norm_visual.png"
        if tfidf_visual_subset:
            save_matrix_visual(
                row_labels=tfidf_visual_subset["selected_terms"],
                col_labels=tfidf_visual_subset["doc_labels"],
                values=tfidf_visual_subset["tf_normalized_values"],
                annotations=build_matrix_annotations(tfidf_visual_subset["tf_normalized_values"], decimals=6),
                title="TF Normalisasi",
                output_path=output,
                cmap="YlOrRd",
            )
        else:
            create_empty_visual(output, "TF Normalisasi", "Data TF normalisasi belum tersedia.")
        visual_urls["tf_norm_visual"] = f"/resources/{job_id}/{output.name}"

        output = job_resource_dir / "df_idf_visual.png"
        if tfidf_visual_subset:
            df_idf_annotations = np.column_stack(
                [
                    build_matrix_annotations(tfidf_visual_subset["df_idf_values"][:, :1], decimals=0),
                    build_matrix_annotations(tfidf_visual_subset["df_idf_values"][:, 1:], decimals=6),
                ]
            )
            save_matrix_visual(
                row_labels=tfidf_visual_subset["selected_terms"],
                col_labels=["DF", "IDF"],
                values=tfidf_visual_subset["df_idf_values"],
                annotations=df_idf_annotations,
                title="DF dan IDF",
                output_path=output,
                cmap="YlGnBu",
            )
        else:
            create_empty_visual(output, "DF dan IDF", "Data DF dan IDF belum tersedia.")
        visual_urls["df_idf_visual"] = f"/resources/{job_id}/{output.name}"

        output = job_resource_dir / "tfidf_visual.png"
        if tfidf_visual_subset:
            save_matrix_visual(
                row_labels=tfidf_visual_subset["selected_terms"],
                col_labels=tfidf_visual_subset["doc_labels"],
                values=tfidf_visual_subset["tfidf_values"],
                annotations=build_matrix_annotations(tfidf_visual_subset["tfidf_values"], decimals=6),
                title="Perhitungan TF-IDF",
                output_path=output,
                cmap="viridis",
            )
        else:
            create_empty_visual(output, "Perhitungan TF-IDF", "Data TF-IDF belum tersedia.")
        visual_urls["tfidf_visual"] = f"/resources/{job_id}/{output.name}"

        fig, ax = plt.subplots(figsize=(7, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="YlGnBu", xticklabels=SENTIMENT_ORDER, yticklabels=SENTIMENT_ORDER, ax=ax)
        ax.set_title("Confusion Matrix")
        ax.set_xlabel("Kelas Model")
        ax.set_ylabel("Aktual")
        output = job_resource_dir / "confusion_matrix.png"
        save_plot(fig, output)
        visual_urls["confusion_matrix"] = f"/resources/{job_id}/{output.name}"

        output = job_resource_dir / "classification_report_visual.png"
        save_text_report_visual(report_text, "Classification Report", output)
        visual_urls["classification_report_visual"] = f"/resources/{job_id}/{output.name}"

        metrics_df = pd.DataFrame({"Metrik": list(metrics.keys()), "Nilai": list(metrics.values())})
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(data=metrics_df, x="Metrik", y="Nilai", hue="Metrik", palette="mako", legend=False, ax=ax)
        ax.set_ylim(0, 1)
        ax.set_title("Evaluasi Model")
        output = job_resource_dir / "metrics_visual.png"
        save_plot(fig, output)
        visual_urls["metrics_visual"] = f"/resources/{job_id}/{output.name}"

        update_step(job_id, "visual", "done", "Visualisasi selesai dibuat", progress=98)
        append_log(job_id, "Visualisasi tersusun")

        summary = {
            "dataset_rows": int(len(raw_df)),
            "labeled_rows": int(len(labeled_df)),
            "unlabeled_rows": int(unlabeled_count),
            "train_rows": int(X_train.shape[0]),
            "test_rows": int(X_test.shape[0]),
            "feature_count": int(X.shape[1]),
            "selected_steps": config["preprocessing_steps"],
            "tuning_used": tuning_used,
            "best_params": best_params,
            "grid_best_score": round(search_score, 4) if search_score is not None else None,
            "class_weight_map": class_weight_map,
            "class_weight_map_balanced": class_weight_map_balanced,
            "oversampling_applied": oversampling_applied,
            "train_distribution_before": {label: int(train_distribution_before[label]) for label in SENTIMENT_ORDER},
            "train_distribution_after": {label: int(pd.Series(balanced_train_counts).reindex(SENTIMENT_ORDER, fill_value=0)[label]) for label in SENTIMENT_ORDER},
            "test_distribution": {label: int(test_distribution[label]) for label in SENTIMENT_ORDER},
            "metrics": {key: round(value, 4) for key, value in metrics.items()},
            "label_counts": {label: int(class_counts[label]) for label in SENTIMENT_ORDER},
            "stage_tables": stage_tables,
            "visual_urls": visual_urls,
            "metrics_table": build_metrics_table(metrics),
            "report_html": report_html,
            "tfidf_table": top_tfidf_html,
            "impact_table": impact_df.round(2).to_html(classes="table table-striped table-sm mb-0", index=False, border=0),
            "split_table": split_df.to_html(classes="table table-striped table-sm mb-0", index=False, border=0),
        }

        summary = to_json_ready(summary)

        with open(summary_path, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)

        update_training_run(
            job_id,
            status="completed",
            finished_at=now_str(),
            tuning_used=int(tuning_used),
            best_params=json_dumps(best_params),
            metrics=json_dumps({key: round(value, 4) for key, value in metrics.items()}),
            summary_path=str(summary_path),
            model_path=str(model_path),
            error=None,
        )
        finish_job(job_id, summary)
        append_log(job_id, "Rangkaian analisis")
    except Exception as exc:
        traceback.print_exc()
        message = str(exc)
        update_training_run(job_id, status="failed", finished_at=now_str(), error=message)
        fail_job(job_id, message)
        append_log(job_id, f"Status komputasi: {message}")


@app.route("/")
@app.route("/dashboard")
def dashboard():
    stats = get_dashboard_stats()
    recent_dataset = get_recent_dataset(20)
    latest_completed_run = get_latest_completed_run()
    return render_template(
        "index.html",
        stats=stats,
        recent_dataset=recent_dataset,
        latest_completed_run=latest_completed_run,
    )


@app.route("/dataset/import", methods=["POST"])
def import_dataset():
    dataset_file = request.files.get("dataset_file")
    if not dataset_file or not dataset_file.filename:
        flash("Arsip dataset belum tersedia.", "warning")
        return redirect(url_for("dashboard"))

    filename = f"{uuid.uuid4().hex}_{secure_filename(dataset_file.filename)}"
    upload_path = UPLOAD_DIR / filename
    dataset_file.save(upload_path)

    try:
        imported_df = read_dataset(upload_path)
        if imported_df.empty:
            flash("Arsip dataset kosong.", "warning")
            return redirect(url_for("dashboard"))

        comment_column = detect_comment_column(list(imported_df.columns))
        score_column = detect_score_column(list(imported_df.columns))
        if not score_column:
            flash("Kolom rating/score tidak tersedia pada arsip dataset.", "error")
            return redirect(url_for("dashboard"))

        rows = (
            imported_df[[comment_column, score_column]]
            .rename(columns={comment_column: "content", score_column: "score"})
            .to_dict("records")
        )
        result = insert_dataset_rows(rows, source="Import File", batch_name=dataset_file.filename)
        flash(
            f"Data tercatat: {result['inserted']} | Duplikat: {result['duplicates']} | Tidak valid: {result['invalid']}.",
            "success",
        )
    except Exception as exc:
        flash(f"Pembacaan arsip dataset: {exc}", "error")
    finally:
        if upload_path.exists():
            upload_path.unlink()

    return redirect(url_for("dashboard"))


@app.route("/dataset/manual", methods=["POST"])
def manual_dataset():
    content = request.form.get("manual_comment", "").strip()
    score = request.form.get("manual_rating", "").strip()
    result = insert_dataset_rows(
        [{"content": content, "score": score}],
        source="Input Manual",
        batch_name="Manual",
    )
    if result["inserted"]:
        flash("Data manual tercatat di database.", "success")
    elif result["duplicates"]:
        flash("Data identik sudah tersedia di database.", "warning")
    else:
        flash("Data manual tidak valid. Komentar dan rating 1-5 diperlukan.", "error")
    return redirect(url_for("dashboard"))


@app.route("/dataset/clear", methods=["POST"])
def clear_dataset_route():
    deleted = clear_dataset()
    flash(f"Jumlah data pada korpus: {deleted}.", "success")
    return redirect(url_for("dashboard"))


@app.route("/train", methods=["POST"])
def train():
    dataset_df = load_dataset_for_training()
    if dataset_df.empty:
        return jsonify({"ok": False, "message": "Dataset database masih kosong."}), 400

    config = {
        "preprocessing_steps": request.form.getlist("preprocess"),
        "test_size": float(request.form.get("split_ratio", 0.2)),
        "enable_tuning": False,
        "depth_candidates": [6],
        "learning_rate_candidates": [0.05],
        "iteration_candidates": [300],
        "l2_leaf_reg_candidates": [5],
        "max_features": int(request.form.get("max_features", 4000)),
        "ngram_max": int(request.form.get("ngram_max", 1)),
    }

    if config["test_size"] <= 0 or config["test_size"] >= 0.5:
        return jsonify({"ok": False, "message": "Train/Test split harus berada pada rentang 0.05 sampai 0.50."}), 400

    job_id = uuid.uuid4().hex
    init_job(job_id)
    create_training_run(job_id, config, len(dataset_df))

    worker = threading.Thread(target=run_training, args=(job_id, config), daemon=True)
    worker.start()

    return jsonify({"ok": True, "job_id": job_id, "status_url": f"/job/{job_id}/status"})


@app.route("/job/<job_id>/status")
def job_status(job_id):
    job = get_job(job_id)
    if not job:
        run = get_training_run(job_id)
        if not run:
            return jsonify({"ok": False, "message": "Job tidak ditemukan."}), 404
        return jsonify(
            {
                "ok": True,
                "job_id": job_id,
                "status": run["status"],
                "progress": 100 if run["status"] == "completed" else 0,
                "message": run["error"] or run["status"],
                "error": run["error"],
                "result_url": f"/hasil?job_id={job_id}",
                "steps": [],
                "logs": [],
            }
        )
    return jsonify({"ok": True, **job})


@app.route("/hasil")
def results():
    runs = list_training_runs()
    selected_job_id = request.args.get("job_id")
    current_run = None
    if selected_job_id:
        current_run = get_training_run(selected_job_id)
    if not current_run and runs:
        current_run = runs[0]

    summary = load_summary(current_run["summary_path"]) if current_run and current_run.get("summary_path") else None
    return render_template("result.html", runs=runs, current_run=current_run, summary=summary)


@app.route("/hasil/<job_id>/hapus", methods=["POST"])
def delete_result_run(job_id):
    success, message = delete_training_run(job_id)
    flash(message, "success" if success else "warning")
    return redirect(url_for("results"))


@app.route("/uji-model", methods=["GET", "POST"])
def test_model():
    latest_run = get_latest_completed_run()
    prediction = None
    comment_value = ""

    if request.method == "POST":
        comment_value = request.form.get("comment", "").strip()
        if not latest_run or not latest_run.get("model_path"):
            flash("Model belum tersedia.", "warning")
            return redirect(url_for("test_model"))
        if not comment_value:
            flash("Teks komentar belum tersedia.", "warning")
            return redirect(url_for("test_model"))

        artifact = joblib.load(latest_run["model_path"])
        processed_comment = preprocess_single_text(comment_value, artifact["preprocessing_steps"])
        if not processed_comment:
            processed_comment = comment_value
        vectorized = artifact["vectorizer"].transform([processed_comment])
        predicted_label = artifact["model"].predict(vectorized).ravel()[0]
        prediction = {
            "original_text": comment_value,
            "processed_text": processed_comment,
            "predicted_label": predicted_label,
            "model_job_id": latest_run["job_id"],
            "preprocessing_steps": artifact["preprocessing_steps"],
        }

    return render_template("test_model.html", latest_run=latest_run, prediction=prediction, comment_value=comment_value)


@app.route("/resources/<job_id>/<path:filename>")
def resource_file(job_id, filename):
    return send_from_directory(RESOURCE_DIR / job_id, filename)


init_db()
reconcile_orphaned_training_runs()


if __name__ == "__main__":
    app.run(debug=True)
