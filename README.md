# Blue Jays 2025 Postseason Pitching Dashboard

Interactive Streamlit dashboard for the MATH6650 final project.

## Files
- `app.py`: the dashboard
- `prep.py`: feature engineering, ported from `BlueJaysAnalysis.ipynb`
- `Data_MLB_2025_StatcastPostseason_PitchByPitch_20251102a.csv`: Kaggle data (janus137)
- `requirements.txt`, `.streamlit/config.toml`: dependencies and light theme

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Publish (free public URL)
1. Create a **public** GitHub repo and upload everything in this folder, including the hidden `.streamlit` folder and the CSV (6 MB is fine for GitHub).
2. Go to https://share.streamlit.io, sign in with GitHub, click **Create app**.
3. Pick the repo, branch `main`, main file `app.py`, then **Deploy**.
4. You'll get a URL like `https://<name>.streamlit.app` to submit.
