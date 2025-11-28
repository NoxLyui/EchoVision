一個圖像檢索系統，使用 PyTorch 的 Swin Transformer 提取特徵，並將向量存入 Milvus 做相似檢索。

## 需求
- Python 3.10+
- Milvus 2.x 已啟動（預設 `localhost:19530`），或透過環境變數設定：
  - `MILVUS_URI`（優先）
  - `MILVUS_HOST` / `MILVUS_PORT`，可選 `MILVUS_USER` / `MILVUS_PASSWORD`
- `pip install -r requirements.txt`

## 快速使用
1) 建立向量庫（自動建立 collection）
```
python swin_milvus_demo.py ingest --dir ./images
```

2) 查詢相似圖片
```
python swin_milvus_demo.py search --image ./query.jpg --topk 5
```

## 參數
- `--collection`：Milvus collection 名稱，預設 `image_collection`
- `--device`：運行設備，預設自動偵測 `cuda`/`cpu`


3) 啟動
python .\swin_milvus_demo.py --collection image_collection search --image data/images/mixed/cat.jpg --topk 5