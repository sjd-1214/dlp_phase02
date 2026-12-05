# Urdu Podcast Emotion Analyser — Task 5

**Live app: https://emotionx.streamlit.app/**

Streamlit app that predicts a 12-class emotion for every clip of a transcribed Urdu
podcast episode, and shows how emotion moves across the episode.

## Contents

| file | |
|---|---|
| `app.py` | the application |
| `emotion_model.joblib` | trained classifier, 390 KB |
| `model_meta.json` | encoder name, classes, held-out scores |
| `requirements.txt` | pinned dependencies |

**No project data, audio or labels are in this repository** (course handout, section 3).
The text encoder is downloaded from Hugging Face at first run.

## Model

```
text → paraphrase-multilingual-MiniLM-L12-v2 (118M, mean pooling, 128 tokens)
     → StandardScaler → PCA(256) → LogisticRegression(class_weight="balanced")
     → one of 12 emotions
```

MiniLM was chosen over XLM-RoBERTa deliberately. The two are statistically tied on
emotion (UAR 0.2156 vs 0.2151 over 3 seeds), but MiniLM has 118M parameters against
278M — XLM-R in fp32 does not fit the ~1 GB limit of Streamlit Community Cloud's free
tier, and MiniLM is roughly twice as fast on CPU.

Scores are measured on **held-out episodes**, never on training data:

| | value |
|---|---|
| macro-F1 | 0.133 |
| UAR | 0.214 |
| majority-class floor (macro-F1) | 0.063 |

The model is about twice the trivial floor. That is a real signal and a weak one — the
app says so on its own front page rather than overselling itself.

## Input

A CSV with at least:

| column | meaning | also accepted |
|---|---|---|
| `start_s` | clip start, seconds from episode start | `start`, `start_sec`, `start_seconds` |
| `transcript` | Urdu text of the clip | `human_transcript`, `text` |

A missing column produces a specific error naming what is absent, what it is for, the
alternative names accepted, and the columns actually found.

## Output

- per-clip predictions with confidence, downloadable as CSV
- emotion trend over the episode in 5-minute bins
- per-clip emotion timeline
- distribution across the whole episode

## Running locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploying to Streamlit Community Cloud

1. Push **this folder only** to a public GitHub repository. Do not add project CSVs.
2. Go to <https://share.streamlit.io>, sign in with GitHub, **New app**.
3. Pick the repo and branch, set main file to `app.py`, click **Deploy**.
4. First boot takes 3–5 minutes while Torch and the encoder download. Later visits are
   fast: `@st.cache_resource` keeps the encoder in memory for the container's lifetime.

Deployed at **https://emotionx.streamlit.app/**.

The report cites this URL; include a screenshot of it analysing an episode that was
**not** used for training.

## Honest limitations

Emotion in speech lives mostly in prosody — tone, pace, loudness — and this model reads
only text. Treat an individual clip's prediction as unreliable; the aggregate trend is
the useful output. Clips containing no Urdu (a handful in the source data were damaged
upstream by an encoding fault) are flagged in the app and their predictions should be
ignored.
