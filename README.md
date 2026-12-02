# CNQ App

A browser app for **censored non-crossing quantile regression**: predict the full survival-time distribution for each subject.
It opens in your web browser, but the app and your data stay on the machine it runs on: your own Google Cloud workstation (recommended) or your own computer. Your data is never uploaded anywhere else.

First-time setup takes about 10 minutes.

**Contents**

- [Quick start](#quick-start)
- [Run on Google Cloud (Cloud Workstations)](#run-on-google-cloud-cloud-workstations)
  - [Load your own data](#load-your-own-data)
  - [Your data stays on your workstation](#your-data-stays-on-your-workstation)
  - [What is saved](#what-is-saved)
  - [Open it again later](#open-it-again-later)
  - [Using Vertex AI Workbench instead](#using-vertex-ai-workbench-instead)
- [Typical workflow](#typical-workflow)
- [Preparing your data](#preparing-your-data)
- [Run on your own computer (Windows / Mac)](#run-on-your-own-computer-windows--mac)
- [Troubleshooting](#troubleshooting)
- [Citation](#citation)

---

## Quick start

Every setup follows the same three steps. Only the link you open at the end differs: on a Google Cloud workstation, Ctrl+click the link CNQ prints; on your own computer, open http://127.0.0.1:8000/. The sections below give the details.

![Start CNQ in three steps: git clone --recursive, python run.py, then open the link CNQ prints](cnq_app/docs/images/cnq-start-three-steps.png)

---

## Run on Google Cloud (Cloud Workstations)

1. **Launch your workstation.** In the Google Cloud console, open **Cloud Workstations** (search for "Workstations" in the top search bar). Under **My workstations**, find your Python workstation, click **Start** if it is stopped, then click **Launch**.

   ![Click Launch on your workstation](cnq_app/docs/images/ws-launch.png)

2. **Wait for the editor.** A new browser tab opens with a code editor. It can take a few minutes to load the first time.
3. **Open a terminal.** Right-click the empty space in the top bar, to the right of the **Welcome** tab, and choose **New Terminal**.

   ![Right-click next to the Welcome tab and choose New Terminal](cnq_app/docs/images/ws-terminal-menu.png)

4. **First time only — download the app** in that terminal:
   ```
   git clone --recursive https://github.com/IsaacPan1/Deepcnq_app
   ```
   Keep `--recursive`: it also downloads the `deepcnq` folder the app trains with. If you already cloned without it (the `deepcnq` folder is empty, or CNQ warns "deepcnq repository not found"), run this once:
   ```
   cd ~/Deepcnq_app
   git submodule update --init --recursive
   ```
5. **Start CNQ:**
   ```
   cd ~/Deepcnq_app/cnq_app
   python run.py 8000
   ```
   The first time, it installs what it needs, which takes a few minutes.
6. **Open the app: Ctrl+click the link CNQ prints** (Cmd+click on a Mac). Every workstation has its own address, so CNQ prints yours:

   ![Ctrl+click the link CNQ prints in the terminal](cnq_app/docs/images/ws-terminal-link.png)

   Use that `https://8000-…cloudworkstations.dev/` link, not the `http://127.0.0.1:8000/` one, which does not open from your browser here. If you don't see the link, take the editor's address from your browser bar and change the number at the very start (`80-…`) to `8000-…`.

Keep the terminal open while you use the app. To stop it, click the terminal and press **Ctrl+C**.

> **8000 can be any number.** If that number is already in use, CNQ prints a one-line message. Start it on a different number, for example `python run.py 8001`. The link CNQ prints will use the new number.

### Load your own data

There are two ways to load a CSV, both available on the **Train** and **Predict** tabs:

1. **Upload from your own computer.** Drag a file onto the upload box, or click it to pick one. This sends the file from your computer through your browser, so it is fine for small files and is capped at **64 MB**.
2. **Use a file already on the workstation.** This suits real or large data. Drag the CSV into the **Explorer** panel on the left of the editor (or right-click a folder there and choose **Upload…**), then right-click the file and choose **Copy Path**, *not* Copy Relative Path. Paste it into CNQ's **"or paste a file path"** field next to the upload box and press Enter or click **Load from path**. The path looks like `/home/user/Deepcnq_app/mydata.csv`. CNQ reads it straight from the workstation's disk, so there is no 64 MB limit, and data already on the workstation never needs to be downloaded to your computer.

### Your data stays on your workstation

- **The app only exists on your own workstation, and only while you have it running.** The link stops working when you stop the server (Ctrl+C) or stop the workstation.
- **It is not a public link.** Opening it requires signing in to Google with an account that has access to your workstation, which by default is only you.
- **Your data stays on the workstation.** Files you load are read from its disk and copied into `cnq_app/jobs/uploads` on that same workstation. Nothing is sent anywhere else.
- **Other people can use port 8000 at the same time.** They are on their own workstations, so there is no clash and nothing is shared with you.

### What is saved

- **Saved models are kept.** A model you save (a `.cnqmodel` file in `cnq_app/models/`) is still listed on the **Predict** tab whenever you reopen the app. It survives stopping the server, stopping the workstation and `git pull`, as long as your home folder is kept (the usual setup). It is only removed if you delete it in the app or delete the `Deepcnq_app` folder.
- **Download results when a run finishes.** Reports, plots and predictions from your 20 most recent runs stay on disk in `cnq_app/jobs/`, but after you restart the server the app no longer lists past runs. Download the predictions CSV, report or zip when the run completes.
- **No GPU by default.** A standard workstation runs CNQ on its CPU (the startup log shows `cuda False`). Everything works, but training large data takes longer.

### Open it again later

Launch the workstation (steps 1–3), then in a terminal:

```
cd ~/Deepcnq_app/cnq_app
python run.py 8000
```

and Ctrl+click the link it prints. To get the latest version first, stop CNQ and run `cd ~/Deepcnq_app && git pull --recurse-submodules`. New packages install automatically.

### Using Vertex AI Workbench instead

The same app also runs on a Vertex AI Workbench instance. Open JupyterLab (Google Cloud console → **Agent Platform → Notebooks → Workbench** → **Open JupyterLab**), open a terminal (**File → New → Terminal**), run steps 4–5 above, then open your JupyterLab address with `/lab` replaced by `/proxy/8000/` (keep the trailing slash). To load data by path, upload it in JupyterLab's file browser and use **Copy Path** there.

---

## Typical workflow

![CNQ workflow from imported data to predictions or population projections](cnq_app/docs/images/cnq-interface-workflow.png)

Import your data, choose the covariates, let Auto-tune find suitable settings, and save the trained model. You can then use that model to predict outcomes for new subjects or project population-level trends.

---

## Preparing your data

Upload **one CSV file** with **one row per subject**:

| Column | Format |
|---|---|
| Follow-up time | Number greater than 0, same unit for every row (days, months...) |
| Event | `1` = event happened, `0` = censored |
| Covariates | Numbers only; categories as 0/1 columns |
| Subject ID *(optional)* | Any unique value |

No blank cells in the columns you use. A sample dataset and a template are available in the app.
More details are in [`cnq_app/README.md`](cnq_app/README.md).

---

## Run on your own computer (Windows / Mac)

Prefer your own laptop? It is the same app, and your data stays on your computer.

### 1. Install Python and Git (one time only)

**Python 3.11:** https://www.python.org/downloads/release/python-3119/
(scroll down to *Files* and pick the Windows or macOS installer)

> **Windows:** on the first installer screen, tick **"Add python.exe to PATH"**.

**Git**
- **Windows:** install from https://git-scm.com/download/win (the default options are fine)
- **Mac:** Git is installed automatically the first time you run `git`. If a window asks to install "command line developer tools", click **Install**.

### 2. Download the app

Open a terminal:

- **Windows:** Start menu → type `cmd` → press Enter
- **Mac:** Cmd+Space → type `Terminal` → press Enter

Copy and paste:

**Windows**
```
cd /d %USERPROFILE%
git clone --recursive https://github.com/IsaacPan1/Deepcnq_app
```

**Mac**
```
cd ~
git clone --recursive https://github.com/IsaacPan1/Deepcnq_app
```

This creates a `Deepcnq_app` folder in your home folder.

### 3. Start the app

**Windows**
```
cd /d %USERPROFILE%\Deepcnq_app\cnq_app
python run.py
```

**Mac**
```
cd ~/Deepcnq_app/cnq_app
python3 run.py
```

The first time, it downloads what it needs, which takes a few minutes. Wait until you see:

```
Serving CNQ app on 127.0.0.1 port 8000
```

### 4. Open the app

Open this address in your browser:

#### http://127.0.0.1:8000/

- Keep the terminal window **open** while you use the app.
- To stop the app, click the terminal and press **Ctrl+C**.

### Open it again later

Open a terminal and paste:

**Windows**
```
cd /d %USERPROFILE%\Deepcnq_app\cnq_app
python run.py
```

**Mac**
```
cd ~/Deepcnq_app/cnq_app
python3 run.py
```

Then open http://127.0.0.1:8000/

### Update to the latest version

**Windows**
```
cd /d %USERPROFILE%\Deepcnq_app
git pull --recurse-submodules
```

**Mac**
```
cd ~/Deepcnq_app
git pull --recurse-submodules
```

Then start the app as usual. If new packages are needed, they install automatically.

For a very large file on your own computer you can also type its path into the **"or paste a file path"** field instead of dragging it in.

---

## Troubleshooting

**On Google Cloud (Cloud Workstations)**

| Problem | Fix |
|---|---|
| "deepcnq repository not found", or the `deepcnq` folder is empty | The app was cloned without `--recursive`. Run `cd ~/Deepcnq_app && git submodule update --init --recursive`, then start CNQ again. |
| The `http://127.0.0.1:8000/` link doesn't open | That address only works inside the workstation. Ctrl+click the `https://8000-…cloudworkstations.dev/` link CNQ prints instead. |
| "Port … is already in use" | Start CNQ on another number, for example `python run.py 8001`, and Ctrl+click the new link it prints. |
| "Could not load that path" | The file must be on the workstation (dragged into the editor's Explorer). Use right-click → **Copy Path**, not Copy Relative Path. |
| The link stopped working | The server isn't running (the terminal was closed or the workstation was stopped). Launch the workstation, then run `python run.py 8000` again. |
| On Vertex AI Workbench: blank page or "404: Not Found" | Use the address ending in `/proxy/8000/` with the trailing slash, not `/lab`, then hard refresh with **Ctrl+Shift+R**. |

**On your own computer**

| Problem | Fix |
|---|---|
| `git` is not recognized (Windows) | Install Git from https://git-scm.com/download/win, then open a **new** terminal. |
| `python` is not recognized (Windows) | Reinstall Python and tick **"Add python.exe to PATH"**, then open a **new** terminal. |
| "destination path 'Deepcnq_app' already exists" | You already downloaded it. Skip to *3. Start the app*, or see *Update to the latest version*. |
| "Repository not found" when starting the app | Run `git submodule update --init --recursive` inside the `Deepcnq_app` folder, then start again. |
| "Port 8000 is already in use" | Run `python run.py 8001` (Mac: `python3 run.py 8001`) and open http://127.0.0.1:8001/ |
| Page looks plain or buttons don't work | Use exactly `http://127.0.0.1:8000/`, then press **Ctrl+Shift+R** (Mac: **Cmd+Shift+R**). |
| Red banner about missing packages, or installation failed | Check your internet connection, then run `python run.py --reinstall` (Mac: `python3 run.py --reinstall`). |
| `No Python at ...` (a moved or uninstalled Python) | Delete the `.venv` folder inside `cnq_app` and run `run.py` again — it rebuilds the environment from scratch. |

Still stuck? [Open an issue](https://github.com/IsaacPan1/Deepcnq_app/issues) or contact **Isaac, your-email@unc.edu**.

---

## Citation

Huang S, Qu Z, Hua Z, Shen G, Tang R, Zhu H. *Non-crossing deep quantile regression for distributional survival prediction.* arXiv:2608.16864 (2026).
Method code: https://github.com/BIG-S2/deepcnq
