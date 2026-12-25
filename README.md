# Wine tahmin sayfası

Bu proje, şarap verilerini sınıflandıran bir PyTorch modeli ve FastAPI ile hazırlanmış bir tahmin arayüzü içerir. `Wine_dataset_work.ipynb` modelin eğitim çalışmasını, `wine.data` ise notebook'ta kullanılan veri dosyasını içerir.

Notebook'u çalıştırmak için uygulama bağımlılıklarına ek olarak Jupyter, pandas, numpy, seaborn, matplotlib, scikit-learn ve torchmetrics gereklidir. Notebook'u proje klasöründen açın. Son hücrelerdeki yerel Windows dosya yollarını kendi ortamınıza göre değiştirmeniz gerekir.

Python 3 ortamında `python -m pip install -r requirements.txt` komutunu çalıştırın. Ardından `python -m uvicorn app:app --reload` ile başlatıp http://127.0.0.1:8000 adresini açın. Model dosyasını aynı klasörde tutun.

## Ön işleme gerekli

Ağırlık dosyası yalnızca model parametrelerini içerir. Eğitim verisine uygulanan dönüşüm bilinmediği için uygulama yapılandırma sağlanana kadar tahmin yapmaz. Eğitimde kullanılan kaydedilmiş scaler dosyası veya dönüşüm türü ve eğitim kümesinden öğrenilen 13 parametre gereklidir. Bu bilgilerle `preprocessing.json` oluşturun. Eğitim verisinin tamamından yeniden scaler hesaplamak eşdeğer değildir.

JSON içindeki `features` dizisi aşağıdaki sırayla tam olarak verilmelidir:

```json
["alcohol", "malic_acid", "ash", "alcalinity_of_ash", "magnesium", "total_phenols", "flavanoids", "nonflavanoid_phenols", "proanthocyanins", "color_intensity", "hue", "od280/od315_of_diluted_wines", "proline"]
```

Sütun bazında doğrusal dönüşüm için dosya biçimi: `{"type":"affine", "features":[...], "scale":[...], "offset":[...]}`. Her liste 13 elemanlıdır ve dönüşüm `x * scale + offset` şeklindedir. Örneğin StandardScaler için (varsayılan merkezleme ve ölçekleme ile) `scale = 1 / scaler.scale_`, `offset = -scaler.mean_ / scaler.scale_`; MinMaxScaler için `scale = scaler.scale_`, `offset = scaler.min_` kullanın. Gerçek eğitim parametrelerini kullanın; örnekteki `...` geçerli JSON değildir. Başka bir dönüşüm kullanıldıysa kodun buna göre uyarlanması gerekir.

Yalnızca eğitimde gerçekten hiçbir ön işleme uygulanmadığı doğrulanırsa `{"type":"none", "features":[...]}` kullanın. Dosya kaydedildikten sonra sayfayı yenileyin. Softmax değerleri model skorlarıdır; kalibre edilmiş olasılıklar oldukları varsayılmamalıdır.
