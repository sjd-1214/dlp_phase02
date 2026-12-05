# Deployment: you must pin Python 3.12 in the Streamlit Cloud UI

The first deploy failed with:

    Using Python 3.14.10 environment
    error: Because torch==2.5.1 has no wheels with a matching Python ABI tag (cp314)

Streamlit Community Cloud defaulted to Python 3.14, for which PyTorch publishes no
wheels. pip then fell back to building pandas from source and timed out after ~48 min.

`.python-version` and `runtime.txt` are included here, but the setting that reliably
takes effect is in the web UI:

1. https://share.streamlit.io -> your app -> **⋮** -> **Settings**
2. **Advanced settings** -> **Python version** -> choose **3.12**
3. **Save**, then **Reboot app**

If the app already exists with the wrong version, deleting and re-creating it with 3.12
chosen in the deploy dialog is the most reliable route.

Expect the first successful boot to take 3-5 minutes while Torch and the MiniLM encoder
download. Later visits are fast; `@st.cache_resource` keeps the encoder in memory.
