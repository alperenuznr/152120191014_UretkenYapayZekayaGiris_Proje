# Beta-VAE Tabanlı Açıklanabilir Ağ Trafiği Anomali Tespiti

PyTorch ile implementasyonu yapılmış, **β-VAE** (Beta Variational Autoencoder) + **XAI** katmanı içeren unsupervised ağ trafiği anomali tespit sistemi.  
Birincil veri seti: **UNSW-NB15** · İkincil veri seti: **CICIDS-2017**

---

## Proje Yapısı

```
beta_vae_ids/
├── data/
│   ├── __init__.py
│   ├── loader.py          # Veri yükleme ve ön işleme (UNSW-NB15 + CICIDS-2017)
│   └── datasets/          # CSV dosyaları buraya konur (git'e eklenmez)
├── model/
│   ├── __init__.py
│   └── beta_vae.py        # BetaVAE sınıfı (Encoder · Decoder · loss)
├── results/               # Grafikler ve CSV çıktıları
├── models/                # Eğitilmiş .pt ağırlıkları
├── train.py
├── evaluate.py
├── attribution.py
├── counterfactual.py
├── clustering.py
├── visualize.py
├── requirements.txt
└── README.md
```

---

## Kurulum

```bash
pip install -r requirements.txt
```

GPU opsiyonel — CUDA yoksa CPU otomatik kullanılır.

---

## Veri Setleri

### UNSW-NB15 (zorunlu)

1. https://research.unsw.edu.au/projects/unsw-nb15-dataset adresinden CSV dosyalarını indir.
2. `UNSW_NB15_training-set.csv` ve `UNSW_NB15_testing-set.csv` dosyalarını `data/datasets/` içine koy.

### CICIDS-2017 (isteğe bağlı)

1. https://www.unb.ca/cic/datasets/ids-2017.html adresinden `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` dosyasını indir.
2. `data/datasets/` içine koy.

---

## Kullanım (Sırayla Çalıştır)

### 1 — Eğitim

```bash
# β=1, 4, 8 için üç modeli sırayla eğit:
python train.py --data_path data/datasets/

# Tek bir beta değeri için:
python train.py --data_path data/datasets/ --beta 8 --epochs 100
```

Çıktılar:
- `models/beta_vae_beta1.pt`  `models/beta_vae_beta4.pt`  `models/beta_vae_beta8.pt`
- `results/training_curves_beta{N}.png`

---

### 2 — Değerlendirme (Anomali Tespiti + MIG)

```bash
python evaluate.py --model_path models/ --data_path data/datasets/
```

Çıktılar:
- `results/evaluation_results.csv` — Precision / Recall / F1 / AUC-ROC / MIG tablosu
- `results/confusion_matrix_beta{N}.png`

---

### 3 — Boyut Atıf Analizi

```bash
python attribution.py --model_path models/beta_vae_beta8.pt \
                      --data_path data/datasets/
```

Çıktılar:
- `results/attribution_table.csv` — Her z boyutu için en güçlü özellik eşleşmesi
- `results/attribution_heatmap.png`

---

### 4 — Karşıt-Olgusal Yol Haritası

```bash
python counterfactual.py --model_path models/beta_vae_beta8.pt \
                         --data_path data/datasets/
```

Çıktılar:
- `results/counterfactual_paths.csv`
- `results/counterfactual_path_viz.png`

---

### 5 — Saldırı Tipi Kümeleme

```bash
python clustering.py --model_path models/beta_vae_beta8.pt \
                     --data_path data/datasets/
```

Çıktılar:
- `results/cluster_mapping.csv`
- `results/clustering_tsne.png`
- `results/clustering_tsne_predicted.png`
- `results/confusion_matrix_clusters.png`

---

### 6 — Özet Görseller

```bash
python visualize.py --model_path models/ --data_path data/datasets/
```

Çıktılar:
- `results/tsne_comparison.png`
- `results/beta_comparison_chart.png`
- `results/reconstruction_error_dist.png`

---

## Model Mimarisi

```
Encoder
  Input(D) → Linear(D→64) → BN → ReLU
           → Linear(64→32) → BN → ReLU
           → μ : Linear(32→16)
           → log σ² : Linear(32→16)

Reparameterization: z = μ + ε·σ,  ε ~ N(0,I)

Decoder
  z(16) → Linear(16→32) → BN → ReLU
        → Linear(32→64) → BN → ReLU
        → Linear(64→D)  → Sigmoid
```

**Loss:** `L = MSE(x, x̂) + β · KL(q(z|x) ‖ p(z))`

| β  | Etki |
|----|------|
| 1  | Standart VAE |
| 4  | Artırılmış disentanglement |
| 8  | Maksimum disentanglement — en yorumlanabilir gizli uzay |

---

## Ön İşleme Adımları

| Adım | İşlem |
|------|-------|
| 1 | Kategorik sütunlar (proto, service, state) → Label Encoding |
| 2 | Sayısal sütunlar → `log1p(clip(x, 0))` |
| 3 | Korelasyon filtresi: r > 0.95 olan çiftlerden biri çıkarılır (≈32–35 özellik kalır) |
| 4 | Min-Max normalisation → [0, 1] |
| 5 | Stratified split 70 / 15 / 15 (seed=42) |
| 6 | Eğitim seti: **yalnızca normal trafik** |

---

## Reprodüktibilite

Tüm scriptlerde sabit seed:
```python
torch.manual_seed(42)
np.random.seed(42)
# sklearn fonksiyonlarında: random_state=42
```

---

## Çıktı Özeti

| Dosya | Açıklama |
|-------|----------|
| `results/evaluation_results.csv` | β × metrik karşılaştırma tablosu |
| `results/attribution_table.csv` | Latent boyut → özellik eşleşmeleri |
| `results/counterfactual_paths.csv` | Normal → saldırı geçiş kayıtları |
| `results/cluster_mapping.csv` | Küme → saldırı tipi haritası |
| `results/tsne_comparison.png` | 3 beta için yan yana t-SNE |
| `results/beta_comparison_chart.png` | Tüm metriklerin bar grafiği |
| `results/reconstruction_error_dist.png` | Normal vs saldırı hata dağılımı |
| `results/attribution_heatmap.png` | z boyutları × özellikler ısı haritası |
| `results/counterfactual_path_viz.png` | Anomali skoru vs α grafiği |
| `results/clustering_tsne*.png` | Kümeleme t-SNE görselleri |
