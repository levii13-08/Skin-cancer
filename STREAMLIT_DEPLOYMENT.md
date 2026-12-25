# Deploy DermaLens on Streamlit Community Cloud

## 1. Check the release locally

From the repository root in PowerShell, run the app with the project environment.

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_ui/streamlit_app.py
```

For a clean environment, create a venv with Python 3.11 and install the CPU dependencies with `python -m pip install -r streamlit_ui/requirements.txt` before running Streamlit. Keep the working directory at the repository root so Streamlit reads `.streamlit/config.toml`.

Open http://localhost:8501. Test with a synthetic JPG or PNG, enter age, sex and lesion location, then select **Analyze lesion**. The first prediction loads the model. Check that all seven scores and the Grad-CAM overlay appear. Editing a field should clear the previous result. **Reset** should clear the image and details.

## 2. Prepare the GitHub release

Review the change to `inference.py` before publishing. It loads the five tracked checkpoint parts in memory when the combined file is absent, serializes access to the model, and removes Grad-CAM hooks after each analysis.

From the project root, review the following files and push the release when ready.

```powershell
git add -- .streamlit/config.toml streamlit_ui/streamlit_app.py streamlit_ui/requirements.txt inference.py STREAMLIT_DEPLOYMENT.md
git diff --cached --stat
git ls-files weights
git commit -m "Add DermaLens Streamlit interface and split checkpoint support" -- .streamlit/config.toml streamlit_ui/streamlit_app.py streamlit_ui/requirements.txt inference.py STREAMLIT_DEPLOYMENT.md
git push origin main
```

Confirm that GitHub shows `config.py`, `model.py`, `utils.py` and `weights/best_model.pth.part0` through `.part4` alongside the release files. All five parts are already tracked. Keep the combined checkpoint, virtual environment and test images local.

## 3. Create the cloud app

1. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/) using GitHub and authorize repository access.
2. Choose **Create app** and the option to deploy from GitHub. Enter the settings below.
3. In **Advanced settings**, select Python 3.11. This app gets its model from the repository and needs no API keys.
4. Choose an available subdomain, select **Deploy**, and open the build logs. Check that installation uses the CPU builds of torch and torchvision. Community Cloud checks the [entrypoint directory first](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies), so use the exact path below.

| Setting | Value |
| --- | --- |
| Repository | `levii13-08/Skin-cancer` |
| Branch | `main` |
| Main file path | `streamlit_ui/streamlit_app.py` |
| Python | 3.11 |
| Visibility | Public for a shareable research demo |

## 4. Verify the public link

- Open the assigned `https://…streamlit.app` URL in a signed-out browser on a second device. Check that no sign-in is required.
- Use a de-identified sample. Check the image preview, top class, seven ranked scores and heatmap. Run another analysis after changing the details. Confirm that a new browser session starts empty.
- Check the logs during the first prediction. A missing checkpoint usually means an outdated `inference.py` or a missing part. If memory runs out, confirm that CPU wheels were installed and retry with a smaller image.
- Share the link after these checks. The demo accepts uploads over the network and has no built-in authentication. Use synthetic or de-identified research examples only.

## Local test evidence and cloud limits

On Windows with Python 3.10.11, Streamlit AppTest loaded the five parts alone, handled malformed uploads and missing fields, and generated seven scores summing to one and a decodable 300 × 300 Grad-CAM JPEG from a synthetic gradient. Repeat analysis, result invalidation, reset and a second empty session passed. The test process peaked at about 747 MiB of resident memory. This measures one local process with a small synthetic input. The Linux Python 3.11 dependencies passed a resolution dry run. Cloud startup, memory under traffic and clinical accuracy remain unverified.

Community Cloud [lists approximate memory limits](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app) up to 2.7 GB and puts idle apps to sleep after 12 hours. A visitor can wake the app. Allow time for model loading on the first analysis after waking.

## Updates and recovery

Community Cloud follows the selected branch. After a push, check the app logs and repeat the sample prediction. If a release fails, revert the offending commit on GitHub and confirm that the previous working version redeploys.

[Official deployment instructions](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
