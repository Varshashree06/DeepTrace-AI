# DeepTrace AI
AI-powered deepfake **image** detection with Grad-CAM and PDF reports, using a trained EfficientNet-B0.

## Setup on Windows with VS Code
1. Install **Python 3.11 or 3.12 (64-bit)** from python.org and tick **Add python.exe to PATH**. Install VS Code and its Python extension.
2. Extract the ZIP. In VS Code choose **File > Open Folder** and pick `DeepTrace_AI` (the folder that contains `app.py`).
3. Open **Terminal > New Terminal**.
4. Create a virtual environment (a private package folder for this project):
   `py -3.12 -m venv .venv` (use `-3.11` if that is your version)
5. Activate it: `.venv\Scripts\activate`
   If PowerShell blocks scripts, run `Set-ExecutionPolicy -Scope Process RemoteSigned`, then activate again.
   You should now see `(.venv)` at the start of the line.
6. Install packages (large download, needed once):
   `python -m pip install --upgrade pip`
   `pip install -r requirements.txt`
7. Launch: `streamlit run app.py`
8. Your browser opens at http://localhost:8501. Stop the app with `Ctrl+C`.

Next time, only repeat steps 3, 5 and 7.

**Checkpoint:** it is already at `models\best_model.pth`. If you move or re-download it, put it back there with that exact name.

**GPU (optional, NVIDIA only):** get the CUDA install command from https://pytorch.org/get-started/locally/, run `pip uninstall torch torchvision`, then run that command. The app selects the GPU automatically.

## Using it
Image Analysis > drop an image > **Analyse Image** > review the result > **Download Analysis Report (PDF)**.

## How the modules work
| File | Role |
|---|---|
| `app.py` | Pages, light/dark theme, session history, result display |
| `model.py` | Builds EfficientNet-B0, checks the checkpoint fingerprint, loads all weights strictly |
| `predict.py` | Validates images, crops the face as in training, normalises, applies sigmoid |
| `gradcam.py` | Gradients of the predicted class at `backbone.features[-1]`, drawn as heatmap and overlay |
| `report_generator.py` | A4 PDF from the stored result (no second inference) |

## Preprocessing
Largest Haar face, square crop with 35% margin, 224×224 `INTER_AREA` resize (as in dataset preparation), then tensor conversion and ImageNet normalisation. Threshold 0.5, no test-time augmentation, matching the reported test metrics.
The notebook's single-image demo differs (rectangular crop, flip averaging, an UNCERTAIN band from 0.35 to 0.65), so its scores may not match. The app keeps REAL/FAKE and flags that band as borderline.

## Troubleshooting
| Problem | Fix |
|---|---|
| `streamlit` is not recognised | Activate `.venv`, or run `python -m streamlit run app.py` |
| `ModuleNotFoundError` | Activate `.venv` and rerun `pip install -r requirements.txt` |
| No matching distribution for torch | Use 64-bit Python 3.11 or 3.12 |
| `DLL load failed` for torch | Install the Microsoft Visual C++ Redistributable (x64), then restart |
| `cv2` has no `CascadeClassifier` | `pip uninstall opencv-python opencv-contrib-python opencv-python-headless`, then reinstall requirements |
| Checkpoint not found or differs | Restore the original file to `models\best_model.pth`. A retrained model needs its new SHA-256 in `model.py` |
| Port in use | `streamlit run app.py --server.port 8502` |

## Privacy and limits
Uploads are held in memory for the session and are not written to disk by the app. Downloaded reports contain the image. Predictions are AI-assisted estimates, not forensic proof.
