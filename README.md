# 🍷 Wine Classification with PyTorch

An end-to-end machine learning project that classifies wines into three categories from their chemical properties. It brings together exploratory analysis, a PyTorch neural network, and a FastAPI web application where users can enter measurements and see a prediction.

## What this project does

- Explores the included wine dataset in a Jupyter notebook.
- Trains a neural network on **13 chemical features** to distinguish **three wine classes**.
- Saves model weights and loads them for inference on the CPU.
- Provides a web form and a JSON API for predictions and class scores.

## Dataset and model

The included `wine.data` file contains **178 samples**: 59 in class 1, 71 in class 2, and 48 in class 3. The first column is the class label; the remaining columns are the input features. The notebook converts labels from 1–3 to 0–2 for training. The API converts predictions back to 1–3.

The notebook uses a stratified 80/20 train/test split (`random_state=42`) and trains a feed-forward network with two 16-unit hidden layers and ReLU activations:

```text
13 inputs → Linear(16) → ReLU → Linear(16) → ReLU → Linear(3)
```

Training uses cross-entropy loss, Adam (`learning rate = 0.001`), and 200 epochs. The notebook records loss and multiclass accuracy during training. Its saved outputs reflect a particular interactive run; rerunning cells or changing initialization can produce different results.

### Preprocessing

The notebook passes **raw feature values** to the model; it does not apply a scaler. The included `preprocessing.json` therefore sets `"type": "none"`, so the application also passes values through without scaling. The configuration checks the feature names and order. If the model is retrained with a different transformation, update the configuration and model together.

## Getting started

Clone this repository and install the application dependencies:

```bash
git clone https://github.com/berhanbuyukunluer/wine-classification.git
cd wine-classification
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on macOS/Linux, then run:

```bash
python -m pip install -r requirements.txt
python -m uvicorn app:app --reload
```

Open **http://127.0.0.1:8000** to use the web interface. Keep `wine_classification.pth` and `preprocessing.json` alongside `app.py`. Interactive API documentation is available at **http://127.0.0.1:8000/docs**.

## Predict through the API

Send a `POST` request to `/api/predict` with exactly 13 finite numbers in the feature order below. This example uses the first sample in the dataset:

```json
{
  "features": [14.23, 1.71, 2.43, 15.6, 127, 2.8, 3.06, 0.28, 2.29, 5.64, 1.04, 3.92, 1065]
}
```

The response contains `class` (1–3) and `probabilities` (three softmax scores, ordered by class). Softmax scores are model outputs and should not be assumed to be calibrated probabilities. `GET /api/status` reports whether the preprocessing configuration is ready.

| Order | Feature | Order | Feature |
| --- | --- | --- | --- |
| 1 | Alcohol | 8 | Nonflavanoid phenols |
| 2 | Malic acid | 9 | Proanthocyanins |
| 3 | Ash | 10 | Color intensity |
| 4 | Alcalinity of ash | 11 | Hue |
| 5 | Magnesium | 12 | OD280/OD315 of diluted wines |
| 6 | Total phenols | 13 | Proline |
| 7 | Flavanoids | | |

## Explore and retrain

To run `Wine_dataset_work.ipynb`, install the notebook dependencies in addition to the application requirements:

```bash
python -m pip install jupyter pandas numpy seaborn matplotlib scikit-learn torchmetrics
jupyter notebook
```

Open the notebook from the project directory so it can find `wine.data`. The training cell saves weights to `models/wine_classification.pth`; the app loads the root-level `wine_classification.pth`. To serve newly trained weights, copy the new file to the project root. The final notebook cells contain Windows-specific paths; adjust them for your environment before running those cells.

## Project structure

| File | Purpose |
| --- | --- |
| `Wine_dataset_work.ipynb` | Data exploration, training, evaluation, and model-saving workflow |
| `wine.data` | Dataset used by the notebook |
| `wine_classification.pth` | Saved model weights used by the application |
| `preprocessing.json` | Feature order and inference preprocessing configuration |
| `app.py` | FastAPI application, model loading, and prediction endpoints |
| `index.html`, `style.css` | Browser interface and styling |
| `requirements.txt` | Application dependencies |
