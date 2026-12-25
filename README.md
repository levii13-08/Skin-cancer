# Skin lesion classification with PyTorch and Grad-CAM

Given a dermoscopic image, age, sex, and lesion location, `SkinCancerHybrid_Pro` ranks seven skin lesion classes and generates a Grad-CAM overlay for the top class. This repository contains the Python inference pipeline and trained model weights.

> [!IMPORTANT]
> This is a research and education prototype. Model scores and heatmaps cannot establish a diagnosis. Use de-identified images you have permission to process.

## Streamlit interface

From the repository root, activate a Python 3.11 virtual environment and run:

```sh
python -m pip install -r streamlit_ui/requirements.txt
python -m streamlit run streamlit_ui/streamlit_app.py
```

Open http://localhost:8501, upload a de-identified JPG or PNG, complete the patient details and select **Analyze lesion**. The first analysis loads the five checkpoint parts automatically. See the [Community Cloud deployment plan](STREAMLIT_DEPLOYMENT.md).

## Python quick start

Run the commands below from the repository root. The Python examples were tested with Python 3.10 on Windows. The model uses CUDA when available and otherwise runs on the CPU.

### 1. Install the dependencies

```sh
git clone https://github.com/levii13-08/Skin-cancer.git
cd Skin-cancer
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on Linux and macOS. Then install the packages.

```sh
python -m pip install -r requirements.txt
```

### 2. Optional checkpoint assembly

The loader reads the five tracked parts in memory when the combined checkpoint is absent. To keep a combined copy locally, save the following as `assemble.py` and run `python assemble.py` from the repository root.

```python
from pathlib import Path
import shutil

weights = Path("weights")
checkpoint = weights / "best_model.pth"
with checkpoint.open("wb") as output:
    for i in range(5):
        with (weights / f"best_model.pth.part{i}").open("rb") as part:
            shutil.copyfileobj(part, output)

print(checkpoint.stat().st_size)  # 193688117
```

If a part is missing, restore it from Git and rerun the assembly step. The combined file is ignored by Git. The reverse operation, `splitweight.py`, splits an existing checkpoint into parts.

### 3. Run a prediction and save the heatmap

Place a dermoscopic image named `lesion.jpg` in the project folder. Save this example as `predict.py`, replace the sample metadata with the image's corresponding values, and run `python -X utf8 predict.py`. The script prints the class scores and writes the overlay to `heatmap.jpg`.

```python
import base64
from pathlib import Path
from inference import run_inference

result = run_inference("lesion.jpg", age=54, sex="male", localization="back")
print(result["top_prediction"], f"{result['top_confidence']:.1%}")
print("Uncertain:", result["is_uncertain"])

for label, score in zip(result["classes"], result["probabilities"]):
    print(f"{label}: {score:.1%}")

overlay = result["gradcam_base64"].split(",", 1)[1]
Path("heatmap.jpg").write_bytes(base64.b64decode(overlay))
```

## Inputs

| Argument | Accepted values |
| --- | --- |
| `image_bytes` | A path or a readable file-like object. For an in-memory upload, wrap the bytes in `io.BytesIO`. |
| `age` | Numeric age in years |
| `sex` | `female`, `male`, or `unknown` |
| `localization` | `abdomen`, `acral`, `back`, `chest`, `ear`, `face`, `foot`, `genital`, `hand`, `lower extremity`, `neck`, `scalp`, `trunk`, `upper extremity`, or `unknown` |

Use the literal string `unknown` for missing sex or location. The encoder gives it a dedicated position. An unrecognized value leaves the entire corresponding group at zero.

## Reading the results

- **Prediction.** `top_prediction` is the highest-scoring class. `top_confidence` is its average softmax score across four image views. Pair `classes` with `probabilities` by index to read all seven scores.
- **Uncertainty.** `margin` is the difference between the two highest scores. For example, 46% and 35% give a margin of 0.11. The code sets `is_uncertain` when the margin is below 0.15.
- **Heatmap.** `gradcam_base64` contains a JPEG data URL. The overlay shows which regions of the original view contributed to the top class through the EfficientNet branch. It does not delineate the lesion boundary.

The seven labels are melanocytic nevi, melanoma, benign keratosis, basal cell carcinoma, actinic keratoses, vascular lesions, and dermatofibroma.

## How the model works

1. [Preprocessing](utils.py) resizes the RGB image to 300 × 300 pixels and normalizes the channels. It encodes age, sex, and location into 19 metadata features.
2. [The model](model.py) combines a ConvNeXt-Tiny and Transformer branch with an EfficientNet-B0 branch using attention. The classifier combines the visual features with the encoded metadata.
3. [Inference](inference.py) averages class scores from the original image, horizontal and vertical flips, and a 90° rotation. Grad-CAM then uses the top class to generate the overlay.

See [config.py](config.py) for the class order, metadata categories, and device selection.
