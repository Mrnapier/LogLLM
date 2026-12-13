import argparse
import json
import os
import re
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from model import LogLLM
from customDataset import CustomDataset, CustomCollator
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

ROOT_DIR = Path(__file__).parent


def resolve_default_ft_path(dataset_name):
    candidate = os.path.join(ROOT_DIR, f"ft_model_{dataset_name}")
    if os.path.exists(candidate):
        return candidate
    if dataset_name == "HDFS_v1":
        hdfs_candidate = os.path.join(ROOT_DIR, "ft_model_HDFS")
        if os.path.exists(hdfs_candidate):
            return hdfs_candidate
    return candidate


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate LogLLM on log anomaly detection datasets.")
    parser.add_argument("--dataset_name", type=str, default="Liberty", help="Dataset name, e.g. BGL, Liberty, HDFS, Thunderbird.")
    parser.add_argument("--data_path", type=str, default=None, help="Path to test.csv.")
    parser.add_argument("--bert_path", type=str, default="google-bert/bert-base-uncased", help="Local path or HuggingFace repo id for BERT.")
    parser.add_argument("--llama_path", type=str, default="meta-llama/Meta-Llama-3-8B", help="Local path or HuggingFace repo id for Llama-3-8B.")
    parser.add_argument("--ft_path", type=str, default=None, help="Path to fine-tuned model directory (ft_model_*).")

    parser.add_argument("--batch_size", type=int, default=16, help="Evaluation batch size (8 or 16 recommended for 15GB T4).")
    parser.add_argument("--max_content_len", type=int, default=100)
    parser.add_argument("--max_seq_len", type=int, default=128)
    parser.add_argument("--max_eval_samples", type=int, default=None, help="Optional subset size for fast smoke evaluation.")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "float16", "fp16", "bfloat16", "bf16"], help="Compute dtype; 'auto' selects float16 on T4.")
    parser.add_argument("--device", type=str, default=None, help="Device string, e.g. 'cuda:0' or 'cpu'.")
    parser.add_argument("--hf_token", type=str, default=None, help="Optional HuggingFace token (defaults to HF_TOKEN env var).")
    parser.add_argument("--output_json", type=str, default=None, help="Optional path to save evaluation metrics as JSON.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def evalModel(model, dataloader, device):
    model.eval()
    if hasattr(model.Llama_model, "config"):
        model.Llama_model.config.use_cache = True

    preds = []

    with torch.no_grad():
        for bathc_i in tqdm(dataloader):
            inputs = bathc_i['inputs']
            seq_positions = bathc_i['seq_positions']

            inputs = inputs.to(device)

            outputs_ids = model(inputs, seq_positions)
            outputs = model.Llama_tokenizer.batch_decode(outputs_ids)

            for text in outputs:
                match = re.search(r'normal|anomalous', text, re.IGNORECASE)
                if match:
                    preds.append(match.group().lower())
                else:
                    print(f'error :{text}')
                    preds.append('')

    preds_copy = np.array(preds)
    preds_bin = np.zeros_like(preds_copy, dtype=int)
    preds_bin[preds_copy == 'anomalous'] = 1
    preds_bin[preds_copy != 'anomalous'] = 0
    gt = dataloader.dataset.get_label()

    precision = precision_score(gt, preds_bin, average="binary", pos_label=1, zero_division=0)
    recall = recall_score(gt, preds_bin, average="binary", pos_label=1, zero_division=0)
    f1 = f1_score(gt, preds_bin, average="binary", pos_label=1, zero_division=0)
    acc = accuracy_score(gt, preds_bin)

    num_anomalous = int((gt == 1).sum())
    num_normal = int((gt == 0).sum())

    print(f'Number of anomalous seqs: {num_anomalous}; number of normal seqs: {num_normal}')

    pred_num_anomalous = int((preds_bin == 1).sum())
    pred_num_normal = int((preds_bin == 0).sum())

    print(f'Number of detected anomalous seqs: {pred_num_anomalous}; number of detected normal seqs: {pred_num_normal}')
    print(f'precision: {precision}, recall: {recall}, f1: {f1}, acc: {acc}')

    return {
        "num_anomalous": num_anomalous,
        "num_normal": num_normal,
        "pred_num_anomalous": pred_num_anomalous,
        "pred_num_normal": pred_num_normal,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "acc": float(acc),
    }


if __name__ == '__main__':
    args = parse_args()

    data_path = args.data_path or f"/mnt/public/gw/SyslogData/{args.dataset_name}/test.csv"
    if not os.path.isfile(data_path):
        raise FileNotFoundError(f"Test CSV not found: {data_path}")

    ft_path = args.ft_path or resolve_default_ft_path(args.dataset_name)
    if not os.path.isdir(ft_path):
        raise FileNotFoundError(f"Fine-tuned model directory not found: {ft_path}")

    device_str = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)
    hf_token = args.hf_token or os.environ.get("HF_TOKEN")

    print(
        f'dataset_name: {args.dataset_name}\n'
        f'data_path: {data_path}\n'
        f'ft_path: {ft_path}\n'
        f'batch_size: {args.batch_size}\n'
        f'max_content_len: {args.max_content_len}\n'
        f'max_seq_len: {args.max_seq_len}\n'
        f'dtype: {args.dtype}\n'
        f'device: {device}'
    )

    dataset = CustomDataset(data_path, max_samples=args.max_eval_samples, seed=args.seed)
    model = LogLLM(
        args.bert_path,
        args.llama_path,
        ft_path=ft_path,
        is_train_mode=False,
        device=device,
        max_content_len=args.max_content_len,
        max_seq_len=args.max_seq_len,
        dtype=args.dtype,
        hf_token=hf_token,
    )

    tokenizer = model.Bert_tokenizer
    collator = CustomCollator(tokenizer, max_seq_len=args.max_seq_len, max_content_len=args.max_content_len)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        collate_fn=collator,
        num_workers=args.num_workers,
        shuffle=False,
        drop_last=False,
    )

    metrics = evalModel(model, dataloader, device)

    if args.output_json:
        out_dir = os.path.dirname(os.path.abspath(args.output_json))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        payload = {
            "dataset_name": args.dataset_name,
            "data_path": data_path,
            "ft_path": ft_path,
            "metrics": metrics,
        }
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"Saved evaluation metrics to {args.output_json}")
