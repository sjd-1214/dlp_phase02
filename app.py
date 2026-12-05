"""Urdu Podcast Emotion Analyser - Task 5

Upload a transcribed episode CSV; get a per-clip emotion prediction, a
5-minute-bin trend chart and a per-clip timeline.

Runs on a free CPU tier. The encoder is loaded once and cached.
No project data, audio or labels are bundled - only code and model weights.
"""
from __future__ import annotations

import io
import json
import re
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
META_PATH = HERE / "model_meta.json"

# A transcript column may legitimately arrive under either name: the handout
# calls it `transcript`, the project CSVs use `human_transcript`.
TEXT_CANDIDATES = ["transcript", "human_transcript", "text"]
TIME_CANDIDATES = ["start_s", "start", "start_sec", "start_seconds"]
BIN_MIN = 5
URDU_RE = re.compile(r"[؀-ۿ]")

st.set_page_config(page_title="Urdu Podcast Emotion Analyser",
                   page_icon="🎙️", layout="wide")


# ----------------------------------------------------------------- resources
@st.cache_resource(show_spinner="Loading encoder (first run only, ~30s)...")
def load_encoder(name):
    """Loaded once per container, then reused for every upload."""
    import torch
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(name)
    mdl = AutoModel.from_pretrained(name)
    mdl.eval()
    torch.set_num_threads(max(1, (torch.get_num_threads() or 2)))
    return tok, mdl


@st.cache_resource
def load_classifier(filename):
    return joblib.load(HERE / filename)


def embed(texts, tok, mdl, max_len, progress=None, batch=32):
    import torch
    out = []
    n = len(texts)
    with torch.no_grad():
        for i in range(0, n, batch):
            chunk = [t if isinstance(t, str) and t.strip() else "." for t in texts[i:i + batch]]
            enc = tok(chunk, padding=True, truncation=True, max_length=max_len,
                      return_tensors="pt")
            h = mdl(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
            out.append(((h * m).sum(1) / m.sum(1).clamp(min=1e-9)).numpy())
            if progress is not None:
                progress.progress(min((i + batch) / n, 1.0),
                                  text=f"Encoding clip {min(i + batch, n):,} of {n:,}")
    return np.vstack(out)


def resolve(df, candidates, label):
    for c in candidates:
        if c in df.columns:
            return c
    return None


# ----------------------------------------------------------------- interface
st.title("🎙️ Urdu Podcast Emotion Analyser")

try:
    meta = json.loads(META_PATH.read_text())
except FileNotFoundError:
    st.error("model_meta.json is missing from the app directory.")
    st.stop()

MODELS = meta["models"]
choice = st.sidebar.radio(
    "Model",
    list(MODELS),
    format_func=lambda k: f"{k} (UAR {MODELS[k]['held_out_uar']:.3f}, "
                          f"acc {MODELS[k]['held_out_accuracy']:.3f})",
    help="Both are the same pipeline; they differ only in class weighting.")
sel = MODELS[choice]
st.sidebar.caption(sel["description"])

st.sidebar.markdown("**Measured on held-out episodes**")
st.sidebar.dataframe(
    pd.DataFrame(MODELS).T[["held_out_macro_f1", "held_out_uar",
                            "held_out_accuracy", "predicted_neutral_share"]]
      .rename(columns={"held_out_macro_f1": "macroF1", "held_out_uar": "UAR",
                       "held_out_accuracy": "acc",
                       "predicted_neutral_share": "pred. neutral"}),
    use_container_width=True)
st.sidebar.caption(
    f"True neutral share is **{meta['true_neutral_share']:.0%}**. Neither model matches "
    f"it: *balanced* predicts neutral far too rarely, *unweighted* far too often. "
    f"That mis-calibration is a real property of this data, not a bug — pick the model "
    f"that suits the question you are asking.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Emotion classes", len(meta["classes"]))
c2.metric("Held-out macro-F1", f"{sel['held_out_macro_f1']:.3f}",
          delta=f"{sel['held_out_macro_f1'] - meta['majority_floor']['macro_f1']:+.3f} vs floor")
c3.metric("Held-out UAR", f"{sel['held_out_uar']:.3f}",
          delta=f"{sel['held_out_uar'] - meta['majority_floor']['uar']:+.3f} vs floor")
c4.metric("Trained on", f"{meta['n_train_clips']:,} clips")

st.caption(
    f"Encoder: `{meta['encoder']}` ({meta['encoder_params_m']}M parameters) · "
    f"classifier: StandardScaler → PCA(256) → logistic regression (`class_weight="
    f"{sel['class_weight']}`) · scores from **held-out episodes**, never training data "
    f"(majority-class floor: macro-F1 {meta['majority_floor']['macro_f1']:.3f})."
)

with st.expander("What this app expects, and what it is honestly good at"):
    st.markdown(f"""
**Input** — a CSV with at least:

| column | meaning |
|---|---|
| `start_s` | clip start, in seconds from the beginning of the episode |
| `transcript` | the Urdu text of the clip (`human_transcript` is also accepted) |

**Output** — per-clip predictions (downloadable), a {BIN_MIN}-minute-bin trend chart,
and a per-clip timeline.

**Limitations, stated plainly.** Emotion in speech is largely carried by *prosody* —
tone, pace, loudness — and this model sees only text. On held-out episodes the better
model reaches macro-F1 {max(m['held_out_macro_f1'] for m in MODELS.values()):.3f}
against a majority-class floor of {meta['majority_floor']['macro_f1']:.3f}: about twice
as good as guessing, and still unreliable on any single clip. Read the aggregate trend,
not an individual prediction. Neither model reproduces the true
{meta['true_neutral_share']:.0%} neutral rate — see the sidebar.
""")

uploaded = st.file_uploader("Upload an episode CSV", type=["csv"])

if uploaded is None:
    st.info("Upload a CSV to begin. Nothing is stored; the file is processed in memory.")
    st.stop()

# ------------------------------------------------------------- column checks
try:
    df = pd.read_csv(uploaded)
except Exception as e:
    st.error(f"Could not read that file as CSV.\n\n`{type(e).__name__}: {e}`")
    st.stop()

if len(df) == 0:
    st.error("That CSV has no rows.")
    st.stop()

text_col = resolve(df, TEXT_CANDIDATES, "transcript")
time_col = resolve(df, TIME_CANDIDATES, "start_s")

missing = []
if text_col is None:
    missing.append(("transcript", TEXT_CANDIDATES, "the Urdu text of each clip"))
if time_col is None:
    missing.append(("start_s", TIME_CANDIDATES, "clip start time in seconds"))

if missing:
    st.error("**This CSV is missing a required column.**")
    for want, alts, why in missing:
        st.markdown(
            f"- **`{want}`** — {why}.  \n"
            f"  Also accepted: {', '.join(f'`{a}`' for a in alts if a != want)}"
        )
    st.markdown("**Columns found in your file:**")
    st.code(", ".join(map(str, df.columns)), language="text")
    st.markdown("Rename the relevant column and upload again.")
    st.stop()

df[time_col] = pd.to_numeric(df[time_col], errors="coerce")
bad_time = int(df[time_col].isna().sum())
if bad_time == len(df):
    st.error(f"`{time_col}` holds no readable numbers — it must be seconds, e.g. `24.38`.")
    st.code(str(df[time_col].head(5).tolist()), language="text")
    st.stop()

work = df[df[time_col].notna()].copy()
work[text_col] = work[text_col].fillna("").astype(str)
no_urdu = int((~work[text_col].str.contains(URDU_RE, regex=True)).sum())

st.success(f"Loaded **{len(work):,} clips** spanning "
           f"**{work[time_col].max()/60:.0f} minutes**.")
notes = []
if bad_time:
    notes.append(f"{bad_time} row(s) dropped: unreadable `{time_col}`")
if no_urdu:
    notes.append(f"{no_urdu} clip(s) contain no Urdu text — predictions there are unreliable")
if notes:
    st.warning(" · ".join(notes))

# -------------------------------------------------------------- run the model
tok, mdl = load_encoder(meta["encoder"])
clf = load_classifier(sel["file"])
bar = st.progress(0.0, text="Starting...")
t0 = time.time()
emb = embed(work[text_col].tolist(), tok, mdl, meta["max_len"], progress=bar)
pred = clf.predict(emb)
proba = clf.predict_proba(emb)
bar.empty()
elapsed = time.time() - t0
st.caption(f"Processed {len(work):,} clips in {elapsed:.1f}s "
           f"({len(work)/max(elapsed,1e-9):.0f} clips/s, CPU).")

work["predicted_emotion"] = pred
work["confidence"] = proba.max(1).round(3)
work["minute"] = (work[time_col] / 60).round(2)
work["bin"] = (work["minute"] // BIN_MIN).astype(int) * BIN_MIN

# ------------------------------------------------------------------- outputs
st.subheader("Per-clip predictions")
show_cols = [c for c in (time_col, "minute", text_col,
                         "predicted_emotion", "confidence") if c in work]
st.dataframe(work[show_cols], use_container_width=True, height=330)

buf = io.StringIO()
work.drop(columns=["bin"]).to_csv(buf, index=False)
st.download_button("⬇️ Download predictions as CSV", buf.getvalue(),
                   file_name="emotion_predictions.csv", mime="text/csv")

st.subheader(f"Emotion trend over the episode ({BIN_MIN}-minute bins)")
counts = work.groupby(["bin", "predicted_emotion"]).size().rename("n").reset_index()
counts["share"] = counts.n / counts.groupby("bin").n.transform("sum")
trend = counts.pivot(index="bin", columns="predicted_emotion", values="share").fillna(0.0)
st.area_chart(trend, height=330)
st.caption("Share of clips assigned each emotion within each 5-minute bin.")

st.subheader("Per-clip emotion timeline")
order = list(trend.sum().sort_values(ascending=False).index)
tl = work[["minute", "predicted_emotion"]].copy()
tl["lane"] = tl.predicted_emotion.map({e: i for i, e in enumerate(order)})
st.scatter_chart(tl, x="minute", y="lane", color="predicted_emotion", height=330)
st.caption("Each point is one clip, placed at its start time. "
           "Lanes: " + " · ".join(f"{i}={e}" for i, e in enumerate(order)))

st.subheader("Distribution across the episode")
dist = (work.predicted_emotion.value_counts(normalize=True)
            .rename("share").to_frame().round(3))
dist["clips"] = work.predicted_emotion.value_counts()
st.dataframe(dist, use_container_width=True)
