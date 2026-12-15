# Free Deployment Guide: GitHub + Streamlit Community Cloud (beginner level)

You will: (1) put the project on GitHub, (2) connect it to Streamlit Community Cloud, (3) get a public link. Both are free.
Allow 20-30 minutes. Websites change their buttons occasionally; if a label differs slightly, look for the closest match.

## Step 0: Check the project folder
The folder `NLP-Multiclass-Text-Classification/` must contain at its **top level**: `app.py`, `text_utils.py`, `model.pkl`, `vectorizer.pkl`, `model_meta.json`, `requirements.txt`.
(`.streamlit/config.toml` is optional.) If `app.py` is inside a sub-folder, deployment will not find it.

## Step 1: Create a GitHub account
1. Go to https://github.com and click **Sign up**. Use your email, choose a username and password, and verify the email.

## Step 2: Create a repository
1. Click the **+** (top right) → **New repository**.
2. Repository name: `NLP-Multiclass-Text-Classification`.
3. Choose **Public** (Streamlit's free tier needs a public repo for the simplest setup).
4. Do **not** tick "Add a README" (you already have one). Click **Create repository**.

## Step 3: Upload your files (two ways, pick one)
### Way A: in the browser (easiest)
1. On the empty repo page click **uploading an existing file**.
2. Open the project folder on your computer, select **everything inside it** (files and folders) and drag it into the GitHub page. Wait until all uploads finish.
   *(The hidden `.streamlit` folder may not show in your file explorer; it is optional and can be skipped.)*
3. Write a message such as `Initial commit` and click **Commit changes**.
4. Confirm that `app.py` and `requirements.txt` are visible on the repository's front page (not inside another folder).

### Way B: with Git (command line)
```bash
cd NLP-Multiclass-Text-Classification
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/<your-username>/NLP-Multiclass-Text-Classification.git
git push -u origin main
```
GitHub asks you to sign in; use a Personal Access Token as the password if asked (Settings → Developer settings → Personal access tokens).

All files here are under 4 MB, far below GitHub's limits (100 MB per file; 25 MB per file for browser upload).

## Step 4: Create a Streamlit Community Cloud account
1. Go to https://share.streamlit.io and click **Continue to sign-in** / **Sign in with GitHub**.
2. Authorise Streamlit to access your GitHub account. If it asks for repository access, allow your new repository.

## Step 5: Deploy the app
1. Click **Create app** (or **New app**) → choose **Deploy a public app from GitHub**.
2. **Repository:** `<your-username>/NLP-Multiclass-Text-Classification`
3. **Branch:** `main`
4. **Main file path:** `app.py`
5. Click **Advanced settings** and choose **Python 3.12** (or 3.13). Leave secrets empty.
6. (Optional) choose a custom app URL, e.g. `bbc-news-classifier`.
7. Click **Deploy**. The first build takes 2-5 minutes while the libraries install. You can watch the log on the right.

## Step 6: Verify it works
1. When the page loads, click an example button (e.g. *Sport*), then **Predict**. You should see the category and a probability bar chart.
2. Test an empty input (a warning should appear) and the **Clear** button.
3. Copy the URL from the browser address bar (looks like `https://<name>.streamlit.app`). **This is your public link.** Paste it into the README, the slides and your submission.
4. Open the link in a private/incognito window (or on your phone) to confirm anyone can open it.

## Step 7: Update the app later
Edit a file locally, then upload it again (Way A: open the file on GitHub → pencil icon, or **Add file → Upload files** with the same name; Way B: `git add . && git commit -m "update" && git push`).
Streamlit redeploys automatically within a minute. You can also use **Manage app → Reboot app**.

## Troubleshooting
| Problem | Likely cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'sklearn'` (or other) | Library missing from `requirements.txt` | Add it (the PyPI name is `scikit-learn`), commit, wait for redeploy |
| Build fails: "No matching distribution found for scikit-learn==1.9.1" | Chosen Python version too old | Delete and redeploy the app, selecting Python 3.12 or 3.13 in Advanced settings |
| `InconsistentVersionWarning` / `AttributeError` / "can't get attribute" when loading `model.pkl` | scikit-learn version at deployment differs from the one used for training | Keep `scikit-learn==1.9.1` pinned, **or** run `pip install -r requirements.txt` then `python train.py` locally and upload the new `model.pkl`, `vectorizer.pkl`, `model_meta.json` |
| `FileNotFoundError: model.pkl` | File not uploaded, or in a sub-folder | The `.pkl` files must be next to `app.py`; re-upload them |
| `ModuleNotFoundError: text_utils` | `text_utils.py` not uploaded | Upload it next to `app.py` |
| "Main file does not exist" | Wrong path in the deploy form | Set Main file path to `app.py` (no folder prefix) |
| GitHub upload rejects a file | File too large or too many files at once | Upload in batches; project files are small, so this is rare |
| App crashes / "Oh no" page | Python error in code | Click **Manage app** (bottom right) to read the logs |
| App shows "This app has gone to sleep" | Free apps sleep after inactivity | Click **Yes, get this app back up!** (takes about 30 seconds). Open the link before your viva |
| Changes not showing | Browser cache or pending rebuild | Hard refresh; check **Manage app → Reboot app** |

## Free-tier limitations to know
* Apps are public (if the repo is public) and share limited CPU/memory (roughly 1 GB RAM). This project is tiny and fits comfortably.
* Inactive apps go to sleep and need a click to wake. Open the link a few minutes before presenting.
* Limits and rules can change; check https://docs.streamlit.io/deploy/streamlit-community-cloud for current details.
* Only deploy files you are happy to be public. This project contains no passwords or private data.
