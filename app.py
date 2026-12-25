from pathlib import Path
import json
import math

import torch
from torch import nn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
FEATURES = ['alcohol', 'malic_acid', 'ash', 'alcalinity_of_ash', 'magnesium', 'total_phenols', 'flavanoids', 'nonflavanoid_phenols', 'proanthocyanins', 'color_intensity', 'hue', 'od280/od315_of_diluted_wines', 'proline']

class WineClassification(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_layer_stack = nn.Sequential(nn.Linear(13, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 3))

    def forward(self, x):
        return self.linear_layer_stack(x)

model = WineClassification()
model.load_state_dict(torch.load(ROOT / 'wine_classification.pth', map_location='cpu', weights_only=True), strict=True)
model.eval()
app = FastAPI()

class PredictionInput(BaseModel):
    features: list[float] = Field(min_length=13, max_length=13)

def preprocessing():
    path = ROOT / 'preprocessing.json'
    if not path.exists():
        raise ValueError('Eğitimde kullanılan ön işleme bilgisi eksik. preprocessing.json dosyasını oluşturun; ayrıntılar için README.md dosyasına bakın.')
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        if data.get('features') != FEATURES:
            raise ValueError('Özellik adları veya sırası beklenen sırayla eşleşmiyor.')
        if data.get('type') == 'none':
            return [1.0] * 13, [0.0] * 13
        if data.get('type') != 'affine':
            raise ValueError('Desteklenmeyen ön işleme türü.')
        scale, offset = data['scale'], data['offset']
        if not isinstance(scale, list) or not isinstance(offset, list) or len(scale) != 13 or len(offset) != 13:
            raise ValueError('scale ve offset 13 elemanlı listeler olmalı.')
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in scale + offset):
            raise ValueError('scale ve offset yalnızca sonlu sayılar içermeli.')
        return scale, offset
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f'Ön işleme yapılandırması geçersiz: {exc}') from exc

@app.get('/')
def index():
    return FileResponse(ROOT / 'index.html')

@app.get('/style.css')
def stylesheet():
    return FileResponse(ROOT / 'style.css', media_type='text/css')

@app.get('/api/status')
def status():
    try:
        preprocessing()
        return {'ready': True, 'message': 'Model ve ön işleme bilgisi hazır.'}
    except ValueError as exc:
        return {'ready': False, 'message': str(exc)}

@app.post('/api/predict')
def predict(body: PredictionInput):
    if not all(math.isfinite(v) for v in body.features):
        raise HTTPException(422, 'Tüm değerler sonlu sayılar olmalı.')
    try:
        scale, offset = preprocessing()
    except ValueError as exc:
        raise HTTPException(503, str(exc)) from exc
    values = [x * s + b for x, s, b in zip(body.features, scale, offset)]
    if not all(math.isfinite(x) for x in values):
        raise HTTPException(422, 'Ön işlenmiş değerler sonlu olmalı.')
    x = torch.tensor([values], dtype=torch.float32)
    if not torch.isfinite(x).all():
        raise HTTPException(422, 'Değerler modelin sayısal aralığı dışında.')
    with torch.inference_mode():
        logits = model(x)
        if not torch.isfinite(logits).all():
            raise HTTPException(422, 'Model sonlu bir sonuç üretemedi.')
        probabilities = torch.softmax(logits, dim=1)[0]
    return {'class': int(probabilities.argmax().item()) + 1, 'probabilities': probabilities.tolist()}
