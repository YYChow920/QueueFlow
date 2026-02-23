# Deploy QueueFlow to Streamlit Community Cloud

This guide covers deploying the QueueFlow UI (`scripts/33_local_ui.py`) to
[Streamlit Community Cloud](https://streamlit.io/cloud) so anyone with the
link can run the demo without installing anything locally.

---

## Prerequisites

| Item | Details |
|------|---------|
| GitHub repo | Public (or private with Streamlit Cloud access) |
| Streamlit Cloud account | Free at <https://share.streamlit.io/> |
| No private videos committed | Raw videos are `.gitignore`-d; only demo configs are in the repo |

---

## 1. Choose the entrypoint

When creating a new app on Streamlit Community Cloud, set:

| Setting | Value |
|---------|-------|
| **Repository** | `<your-github-user>/QueueFlow` |
| **Branch** | `main` |
| **Main file path** | `queueflow/scripts/33_local_ui.py` |

> The entry point **must** include the `queueflow/` prefix because the repo
> root is one level above the Streamlit app directory.

---

## 2. Configuration files the platform reads

| File | Purpose |
|------|---------|
| `queueflow/.streamlit/config.toml` | Streamlit server settings (upload limit, headless mode, telemetry) |
| `queueflow/requirements.txt` | Python dependencies — installed automatically on deploy |
| `queueflow/packages.txt` | System-level (apt) packages — currently installs `ffmpeg` for video processing |

Community Cloud installs `packages.txt` via `apt-get` before `pip install -r requirements.txt`.

---

## 3. Cloud mode

QueueFlow auto-detects cloud deployment and switches to **cloud mode**:

- **Local-file-path input is disabled** — the server cannot access the user's
  local filesystem.
- **Upload mode** is the primary input method (default 200 MB limit).
- **Demo mode** (`configs/demo_voa_queue.yaml`) always works without any upload.
- A cloud-specific warning banner explains the upload size constraints.

### How detection works

The `is_cloud_runtime()` helper checks:

1. A config flag `ui_runtime: cloud` (if you set it in a YAML config).
2. Environment variables set by Streamlit Community Cloud infrastructure
   (`STREAMLIT_SHARING_MODE`, `IS_STREAMLIT_CLOUD`, `STREAMLIT_SERVER_ADDRESS`).

To **force** cloud mode locally (for testing):

```bash
STREAMLIT_SHARING_MODE=1 streamlit run queueflow/scripts/33_local_ui.py
```

---

## 4. Ephemeral disk

Community Cloud apps run on **ephemeral containers**:

- Uploaded videos and processed outputs are stored in `/tmp`-like storage.
- **Data does not persist across reboots / redeploys.**
- Run history (JSON) is written to `data/processed/ui_history/`; it persists
  within a session and across page refreshes, but is lost when the container
  is recycled.

### Implications

| Scenario | Behaviour |
|----------|-----------|
| Upload + run pipeline | Works within the session |
| Page refresh (same session) | `st.session_state` retains last run; disk history reloads |
| Container restart / redeploy | All uploaded videos and outputs are lost |
| Demo config run | Always works (downloads demo clip on demand) |

---

## 5. Upload limits and video codec compatibility

### Upload size

- Default: **200 MB** (set in `.streamlit/config.toml`).
- Community Cloud respects `server.maxUploadSize` but very large values
  may cause timeouts on slow connections.
- **Recommendation:** keep clips to 2–5 minutes, 720p, H.264 MP4.

### Video playback

- **MP4 (H.264):** works in all browsers.
- **WebM (VP8/VP9):** works in Chrome/Firefox; may fail in Safari.
- **AVI / MKV:** generally not playable inline; download required.
- `ffmpeg` is installed via `packages.txt` for server-side processing.

---

## 6. Troubleshooting

| Problem | Fix |
|---------|-----|
| "ModuleNotFoundError: ultralytics" | Ensure `requirements.txt` is at `queueflow/requirements.txt` |
| Upload fails (file too large) | Reduce clip length or resolution; max is 200 MB by default |
| Video won't play inline | Convert to MP4 H.264 before uploading |
| "No configs found" | Verify `queueflow/configs/*.yaml` are committed |
| ffmpeg not found | Ensure `queueflow/packages.txt` contains `ffmpeg` |
| Container restarted, data gone | Expected — ephemeral disk; re-upload and re-run |
| Slow first load | Community Cloud installs dependencies on first boot; subsequent loads are cached |

---

## 7. Quick deploy checklist

- [ ] Push latest code to `main` branch.
- [ ] Verify no private videos are committed (check `.gitignore`).
- [ ] Go to <https://share.streamlit.io/> → **New app**.
- [ ] Set repo, branch, and main file path (`queueflow/scripts/33_local_ui.py`).
- [ ] Click **Deploy**.
- [ ] Wait for build to complete (~2–5 min first time).
- [ ] Test: run demo config end-to-end.
- [ ] Test: upload a small MP4 (<50 MB) and run pipeline.
- [ ] Verify the **Build ID banner** at the top shows the correct git SHA and a recent build time.
- [ ] Share the generated URL.

---

## 8. Verifying a new deployment (Build ID)

After pushing code and redeploying, confirm the app is up-to-date:

1. Open the deployed app in a browser.
2. Check the **Build ID banner** immediately below the page title.
   It shows: `Build <sha> · <utc_time> · Streamlit <ver> · Ultralytics <ver>`.
3. The `<sha>` should match your latest commit (`git rev-parse --short HEAD`).
4. The `<utc_time>` should be recent (within minutes of the deploy/reboot).
5. For full details, expand **🩺 Doctor** → **Build info** section (JSON view).

If the SHA is stale:

- The container may be cached. Go to **Manage app** → overflow menu (⋮) → **Reboot app**.
- See [Reboot your app](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/reboot-your-app) for details.

---

## 9. Updating a deployed app

| Action | Result |
|--------|--------|
| Push to `main` | Community Cloud auto-rebuilds within ~1–2 min |
| Force reboot | **Manage app** → ⋮ → **Reboot app** |
| Check logs | **Manage app** → ⋮ → **View app logs** |
| Delete & redeploy | **Manage app** → ⋮ → **Delete app**, then re-create |

> **Tip:** After a reboot, the first page load may be slow (cold start).
> Subsequent loads are fast within the same container lifecycle.

---

## 10. Path sanitisation (P16.23)

All user-facing UI text uses repo-relative paths (e.g. `data/raw_videos/runtime_uploads/clip.mp4`)
instead of absolute local filesystem paths (e.g. `/Users/.../clip.mp4`).

- The helper `sanitise_display_path()` in `src/ui/workflow.py` converts paths.
- Absolute paths are only shown in the **Doctor** diagnostics panel for debugging.
