import argparse
import os
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
import timm
from pymilvus import (Collection, CollectionSchema, DataType, FieldSchema,
                      connections, utility)
from torchvision import transforms


def load_model(device: torch.device):
    """
    Create a Swin Transformer model that outputs embeddings instead of logits.
    """
    model = timm.create_model(
        "swin_base_patch4_window7_224",
        pretrained=True,
        num_classes=0,
        global_pool="avg",
    )
    model.eval()
    model.to(device)

    preprocess = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
        ]
    )
    return model, preprocess


def connect_milvus() -> None:
    """
    Establish a default Milvus connection using env vars:
    MILVUS_URI or MILVUS_HOST / MILVUS_PORT / MILVUS_USER / MILVUS_PASSWORD.
    """
    uri = os.environ.get("MILVUS_URI")
    host = os.environ.get("MILVUS_HOST", "127.0.0.1")
    port = os.environ.get("MILVUS_PORT", "19530")
    user = os.environ.get("MILVUS_USER")
    password = os.environ.get("MILVUS_PASSWORD")

    if uri:
        connections.connect(alias="default", uri=uri, user=user, password=password)
    else:
        connections.connect(
            alias="default", host=host, port=port, user=user, password=password
        )


def ensure_collection(name: str, dim: int) -> Collection:
    """
    Create the collection if absent; otherwise return the existing one.
    Schema: id (auto int64), path (varchar), embedding (float vector).
    """
    if not utility.has_collection(name):
        fields = [
            FieldSchema(
                name="id", dtype=DataType.INT64, is_primary=True, auto_id=True
            ),
            FieldSchema(
                name="path", dtype=DataType.VARCHAR, max_length=512, is_primary=False
            ),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=dim),
        ]
        schema = CollectionSchema(fields, description="Swin image embeddings")
        collection = Collection(name=name, schema=schema)
    else:
        collection = Collection(name=name)

    if not collection.indexes:
        index_params = {
            "index_type": "IVF_FLAT",
            "metric_type": "L2",
            "params": {"nlist": 1024},
        }
        collection.create_index(field_name="embedding", index_params=index_params)
    return collection


def extract_feature(
    image_path: Path, model: torch.nn.Module, preprocess, device: torch.device
) -> np.ndarray:
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Failed to read image: {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    tensor = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        embedding = model(tensor)
    embedding = torch.nn.functional.normalize(embedding, p=2, dim=1)
    return embedding.squeeze(0).cpu().numpy().astype(np.float32)


def ingest_images(
    image_dir: Path,
    collection: Collection,
    model: torch.nn.Module,
    preprocess,
    device: torch.device,
) -> Tuple[List[int], List[str]]:
    image_paths = sorted(
        [
            p
            for p in image_dir.rglob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        ]
    )
    if not image_paths:
        raise ValueError(f"No images found under {image_dir}")

    vectors: List[np.ndarray] = []
    paths: List[str] = []
    for path in image_paths:
        vectors.append(extract_feature(path, model, preprocess, device))
        paths.append(str(path))

    insert_data = [paths, vectors]
    res = collection.insert(insert_data)
    collection.flush()
    return res.primary_keys, paths


def search_similar(
    query_image: Path,
    collection: Collection,
    model: torch.nn.Module,
    preprocess,
    device: torch.device,
    topk: int,
):
    vector = extract_feature(query_image, model, preprocess, device)
    collection.load()
    results = collection.search(
        data=[vector],
        anns_field="embedding",
        param={"metric_type": "L2", "params": {"nprobe": 32}},
        limit=topk,
        output_fields=["path"],
        consistency_level="Strong",
    )
    hits = []
    for hit in results[0]:
        hits.append({"id": hit.id, "distance": hit.distance, "path": hit.entity.get("path")})
    return hits


def parse_args():
    parser = argparse.ArgumentParser(
        description="Swin Transformer + Milvus image retrieval demo"
    )
    parser.add_argument(
        "--collection",
        default="image_collection",
        help="Milvus collection name (default: image_collection)",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device for inference (default: auto-detect)",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_p = subparsers.add_parser("ingest", help="Ingest a directory of images")
    ingest_p.add_argument("--dir", required=True, type=Path, help="Directory of images")

    search_p = subparsers.add_parser("search", help="Search similar images")
    search_p.add_argument("--image", required=True, type=Path, help="Query image path")
    search_p.add_argument("--topk", type=int, default=5, help="Top-K results")

    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    connect_milvus()
    model, preprocess = load_model(device)
    collection = ensure_collection(args.collection, dim=model.num_features)

    if args.command == "ingest":
        ids, paths = ingest_images(args.dir, collection, model, preprocess, device)
        print(f"Ingested {len(paths)} images into collection '{args.collection}'.")
        print(f"Sample IDs: {ids[:5]}")
    elif args.command == "search":
        hits = search_similar(
            args.image, collection, model, preprocess, device, topk=args.topk
        )
        for rank, hit in enumerate(hits, start=1):
            print(
                f"#{rank}: id={hit['id']}, distance={hit['distance']:.4f}, path={hit['path']}"
            )


if __name__ == "__main__":
    main()
