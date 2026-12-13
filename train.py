import argparse
import os
import random
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm
from torch import nn
from model import LogLLM
from torch.utils.data import DataLoader
from customDataset import CustomDataset, CustomCollator, BalancedSampler
from torch import optim

ROOT_DIR = Path(__file__).parent
PHASE_ORDER = ("1", "2_1", "2_2", "3")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_ft_dir_name(dataset_name):
    return "ft_model_HDFS" if dataset_name == "HDFS_v1" else f"ft_model_{dataset_name}"


def parse_args():
    parser = argparse.ArgumentParser(description="Train LogLLM on log anomaly detection datasets.")
    parser.add_argument("--dataset_name", type=str, default="Liberty", help="Dataset name, e.g. BGL, Liberty, HDFS, Thunderbird.")
    parser.add_argument("--data_path", type=str, default=None, help="Path to train.csv.")
    parser.add_argument("--bert_path", type=str, default="google-bert/bert-base-uncased", help="Local path or HuggingFace repo id for BERT.")
    parser.add_argument("--llama_path", type=str, default="meta-llama/Meta-Llama-3-8B", help="Local path or HuggingFace repo id for Llama-3-8B.")
    parser.add_argument("--ft_path", type=str, default=None, help="Output directory to save fine-tuned adapters and projector.")
    parser.add_argument("--resume_from", type=str, default=None, help="Optional existing ft_model directory to resume training from.")
    parser.add_argument("--start_phase", type=str, default="1", choices=PHASE_ORDER, help="Training phase to start from.")

    parser.add_argument("--n_epochs_1", type=int, default=1)
    parser.add_argument("--n_epochs_2_1", type=int, default=1)
    parser.add_argument("--n_epochs_2_2", type=int, default=1)
    parser.add_argument("--n_epochs_3", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--micro_batch_size", type=int, default=4, help="Per-step batch size (use 1 or 2 on 15GB T4 GPU).")
    parser.add_argument("--lr_1", type=float, default=5e-4)
    parser.add_argument("--lr_2_1", type=float, default=5e-4)
    parser.add_argument("--lr_2_2", type=float, default=5e-5)
    parser.add_argument("--lr_3", type=float, default=5e-5)

    parser.add_argument("--max_content_len", type=int, default=100)
    parser.add_argument("--max_seq_len", type=int, default=128)
    parser.add_argument("--min_less_portion", type=float, default=0.3)
    parser.add_argument("--phase1_max_samples", type=int, default=1000)
    parser.add_argument("--min_samples", type=int, default=50000)
    parser.add_argument("--max_train_samples", type=int, default=None, help="Optional subset size for fast smoke tests.")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--drop_duplicates", action="store_true")

    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "float16", "fp16", "bfloat16", "bf16"], help="Compute dtype; 'auto' selects float16 on T4.")
    parser.add_argument("--gradient_checkpointing", action="store_true", help="Enable gradient checkpointing to save VRAM on T4.")
    parser.add_argument("--save_every_steps", type=int, default=0, help="If > 0, save intermediate weights every N steps.")
    parser.add_argument("--no_save_intermediate", action="store_true", help="Only save after all phases finish.")
    parser.add_argument("--device", type=str, default=None, help="Device string, e.g. 'cuda:0' or 'cpu'.")
    parser.add_argument("--hf_token", type=str, default=None, help="Optional HuggingFace token (defaults to HF_TOKEN env var).")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def print_number_of_trainable_model_parameters(model):
    params = set()
    trainable_model_params = 0
    all_model_params = 0
    for _, param in model.named_parameters():
        all_model_params += param.numel()
        if param.requires_grad:
            params.add(param)
            trainable_model_params += param.numel()
    print(f"all params num: {all_model_params}, trainable param num: {trainable_model_params}")
    return params


def trainModel(
    model,
    dataloader,
    gradient_accumulation_steps,
    n_epochs,
    lr,
    device,
    ft_path=None,
    save_each_epoch=True,
    save_every_steps=0,
):
    if int(n_epochs) <= 0:
        print("n_epochs <= 0, skipping this phase.")
        return

    criterion = nn.CrossEntropyLoss(reduction='mean')

    trainable_model_params = print_number_of_trainable_model_parameters(model)
    optimizer = torch.optim.AdamW(trainable_model_params, lr=lr)
    scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.7)

    normal_tokens = model.Llama_tokenizer('The sequence is normal.')['input_ids']
    anomalous_tokens = model.Llama_tokenizer('The sequence is anomalous.')['input_ids']
    special_normal_tokens = set(normal_tokens) - set(anomalous_tokens)
    special_anomalous_tokens = set(anomalous_tokens) - set(normal_tokens)

    total_steps = n_epochs * len(dataloader)
    scheduler_step = max(int(total_steps / 10), 1)

    print(f'scheduler_step: {scheduler_step}')

    model.train()
    optimizer.zero_grad()
    steps = 0
    for epoch in range(int(n_epochs)):
        total_acc, total_acc_count, total_count, train_loss = 0, 0, 0, 0

        pbar = tqdm(dataloader, desc='Epoch {}/{}'.format(epoch + 1, n_epochs))
        for i_th, bathc_i in enumerate(pbar):
            steps += 1

            inputs = bathc_i['inputs']
            seq_positions = bathc_i['seq_positions']
            labels = bathc_i['labels']

            inputs = inputs.to(device)

            outputs, targets = model.train_helper(inputs, seq_positions, labels)

            loss = criterion(outputs, targets)
            loss = loss / gradient_accumulation_steps

            loss.backward()

            if ((i_th + 1) % gradient_accumulation_steps == 0) or ((i_th + 1) == len(dataloader)):
                optimizer.step()
                optimizer.zero_grad()

            acc_mask = torch.zeros_like(targets, device=device).bool()
            for token in special_normal_tokens.union(special_anomalous_tokens):
                acc_mask[targets == token] = True

            total_acc += (outputs.argmax(1)[acc_mask] == targets[acc_mask]).sum().item()
            total_acc_count += acc_mask.sum().item()

            train_loss += loss.item() * gradient_accumulation_steps * targets.size(0)
            total_count += targets.size(0)

            if steps % scheduler_step == 0:
                scheduler.step()
            pbar.set_postfix(lr=scheduler.get_last_lr()[0], loss=loss.item() * gradient_accumulation_steps)

            if steps % 10000 == 0:
                train_loss_epoch = train_loss / max(total_count, 1)
                train_acc_epoch = total_acc / max(total_acc_count, 1)
                print(
                    f"[Epoch {epoch + 1:{len(str(n_epochs))}}/{n_epochs}] "
                    f"[loss: {train_loss_epoch:3f}]"
                    f"[acc: {train_acc_epoch:3f}]"
                )
                total_acc, total_acc_count, total_count, train_loss = 0, 0, 0, 0

            if ft_path and save_every_steps > 0 and steps % save_every_steps == 0:
                print(f"Saving intermediate checkpoint at step {steps} to {ft_path}...")
                model.save_ft_model(ft_path)

        if total_count > 0:
            train_loss_epoch = train_loss / max(total_count, 1)
            train_acc_epoch = total_acc / max(total_acc_count, 1)
            print(
                f"[Epoch {epoch + 1:{len(str(n_epochs))}}/{n_epochs}] "
                f"[loss: {train_loss_epoch:3f}]"
                f"[acc: {train_acc_epoch:3f}]"
            )

        if ft_path and save_each_epoch:
            print(f"Saving checkpoint at end of epoch {epoch + 1} to {ft_path}...")
            model.save_ft_model(ft_path)


if __name__ == '__main__':
    args = parse_args()
    set_seed(args.seed)

    if args.micro_batch_size < 1:
        raise ValueError(f"micro_batch_size must be >= 1, got {args.micro_batch_size}")
    if args.batch_size < args.micro_batch_size:
        raise ValueError(f"batch_size ({args.batch_size}) must be >= micro_batch_size ({args.micro_batch_size})")

    gradient_accumulation_steps = args.batch_size // args.micro_batch_size
    data_path = args.data_path or f"/mnt/public/gw/SyslogData/{args.dataset_name}/train.csv"
    if not os.path.isfile(data_path):
        raise FileNotFoundError(f"Training CSV not found: {data_path}")

    ft_path = args.ft_path or os.path.join(ROOT_DIR, resolve_ft_dir_name(args.dataset_name))
    device_str = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)
    hf_token = args.hf_token or os.environ.get("HF_TOKEN")

    print(
        f'dataset_name: {args.dataset_name}\n'
        f'data_path: {data_path}\n'
        f'ft_path: {ft_path}\n'
        f'resume_from: {args.resume_from}\n'
        f'start_phase: {args.start_phase}\n'
        f'n_epochs_1: {args.n_epochs_1}\n'
        f'n_epochs_2_1: {args.n_epochs_2_1}\n'
        f'n_epochs_2_2: {args.n_epochs_2_2}\n'
        f'n_epochs_3: {args.n_epochs_3}\n'
        f'batch_size: {args.batch_size}\n'
        f'micro_batch_size: {args.micro_batch_size}\n'
        f'gradient_accumulation_steps: {gradient_accumulation_steps}\n'
        f'lr_1: {args.lr_1}\n'
        f'lr_2_1: {args.lr_2_1}\n'
        f'lr_2_2: {args.lr_2_2}\n'
        f'lr_3: {args.lr_3}\n'
        f'max_content_len: {args.max_content_len}\n'
        f'max_seq_len: {args.max_seq_len}\n'
        f'min_less_portion: {args.min_less_portion}\n'
        f'dtype: {args.dtype}\n'
        f'gradient_checkpointing: {args.gradient_checkpointing}\n'
        f'device: {device}'
    )

    dataset = CustomDataset(
        data_path,
        drop_duplicates=args.drop_duplicates,
        max_samples=args.max_train_samples,
        seed=args.seed,
    )

    model = LogLLM(
        args.bert_path,
        args.llama_path,
        ft_path=args.resume_from,
        is_train_mode=True,
        device=device,
        max_content_len=args.max_content_len,
        max_seq_len=args.max_seq_len,
        dtype=args.dtype,
        gradient_checkpointing=args.gradient_checkpointing,
        hf_token=hf_token,
    )

    tokenizer = model.Bert_tokenizer
    collator = CustomCollator(tokenizer, max_seq_len=args.max_seq_len, max_content_len=args.max_content_len)
    save_each_epoch = not args.no_save_intermediate
    start_idx = PHASE_ORDER.index(args.start_phase)

    effective_phase1_max = min(args.phase1_max_samples, len(dataset))
    effective_min_samples = min(args.min_samples, len(dataset)) if args.max_train_samples is not None else args.min_samples
    drop_last_phase1 = effective_phase1_max >= args.micro_batch_size

    if start_idx <= 0:
        dataloader_max_samples = DataLoader(
            dataset,
            batch_size=args.micro_batch_size,
            num_workers=args.num_workers,
            sampler=BalancedSampler(dataset, target_ratio=args.min_less_portion, max_samples=effective_phase1_max),
            collate_fn=collator,
            drop_last=drop_last_phase1,
        )
        print("*" * 10 + "Start training Llama" + "*" * 10)
        model.set_train_only_Llama()
        trainModel(
            model,
            dataloader_max_samples,
            gradient_accumulation_steps,
            args.n_epochs_1,
            args.lr_1,
            device,
            ft_path=ft_path,
            save_each_epoch=save_each_epoch,
            save_every_steps=args.save_every_steps,
        )
        del dataloader_max_samples
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if start_idx <= 3:
        dataloader = DataLoader(
            dataset,
            batch_size=args.micro_batch_size,
            num_workers=args.num_workers,
            sampler=BalancedSampler(dataset, target_ratio=args.min_less_portion, min_samples=effective_min_samples),
            collate_fn=collator,
            drop_last=len(dataset) >= args.micro_batch_size,
        )

        if start_idx <= 1:
            print("*" * 10 + "Start training projector" + "*" * 10)
            model.set_train_only_projector()
            trainModel(
                model,
                dataloader,
                gradient_accumulation_steps,
                args.n_epochs_2_1,
                args.lr_2_1,
                device,
                ft_path=ft_path,
                save_each_epoch=save_each_epoch,
                save_every_steps=args.save_every_steps,
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if start_idx <= 2:
            print("*" * 10 + "Start training projector and Bert" + "*" * 10)
            model.set_train_projectorAndBert()
            trainModel(
                model,
                dataloader,
                gradient_accumulation_steps,
                args.n_epochs_2_2,
                args.lr_2_2,
                device,
                ft_path=ft_path,
                save_each_epoch=save_each_epoch,
                save_every_steps=args.save_every_steps,
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        print("*" * 10 + "Start training entire model" + "*" * 10)
        model.set_finetuning_all()
        trainModel(
            model,
            dataloader,
            gradient_accumulation_steps,
            args.n_epochs_3,
            args.lr_3,
            device,
            ft_path=ft_path,
            save_each_epoch=save_each_epoch,
            save_every_steps=args.save_every_steps,
        )

    model.save_ft_model(ft_path)
    print(f"Training completed. Fine-tuned model saved to: {ft_path}")
