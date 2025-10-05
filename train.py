import os
import yaml
import torch
import torch.nn as nn
import argparse

from datasets import load_dataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoTokenizer
from llama3_model import Llama3Model, LlamaConfig

class WikiDataset(Dataset):
    def __init__(self, texts, tokenizer, seq_len):
        self.texts = texts
        self.tokenizer = tokenizer
        self.seq_len = seq_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        txt = self.texts[idx]
        tokens = self.tokenizer(txt, truncation=True, padding='max_length', max_length=self.seq_len)
        input_ids = torch.tensor(tokens['input_ids'], dtype=torch.long)
        target_ids = input_ids.clone()
        return input_ids, target_ids


def load_config(path):
    return yaml.safe_load(open(path, 'r'))


def make_model_cfg(cfg):
    m = cfg['model']
    return LlamaConfig(
        vocab_size=m['vocab_size'],
        hidden_size=m['hidden_size'],
        intermediate_size=m['intermediate_size'],
        n_layers=m['n_layers'],
        n_heads=m['n_heads'],
        n_kv_heads=m['n_kv_heads'],
        seq_len=m['seq_len'],
        norm_eps=m['norm_eps']
    )


def train():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--sample_frac', type=float, default=1.0,
                        help='Fraction of dataset to sample (0-1)')
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ds = load_dataset('blo05/cleaned_wiki_en_0-20', split='train')
    if args.sample_frac < 1.0:
        ds = ds.shuffle(seed=42).select(range(int(len(ds) * args.sample_frac)))

    texts = ds['text']
    tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')

    model_cfg = make_model_cfg(cfg)
    dataset = WikiDataset(texts, tokenizer, model_cfg.seq_len)
    loader = DataLoader(dataset, batch_size=cfg['training']['batch_size'], shuffle=True)

    model = Llama3Model(model_cfg).to(device)

    opt_cfg = cfg['optimizer']
    optimizer = AdamW(
        model.parameters(),
        lr=cfg['training']['learning_rate'],
        weight_decay=opt_cfg['weight_decay'],
        betas=(opt_cfg['beta1'], opt_cfg['beta2']),
        eps=opt_cfg['eps']
    )
    sched = CosineAnnealingWarmRestarts(
        optimizer,
        T_0=cfg['training']['max_steps'] - cfg['training']['warmup_steps'],
        eta_min=0
    )

    log_dir = cfg['logging']['log_dir']
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(f"{log_dir}/{cfg['logging']['experiment_name']}")

    criterion = nn.CrossEntropyLoss()
    step = 0; best = float('inf')
    model.train()

    for epoch in range(cfg['training']['num_epochs']):
        for input_ids, target_ids in tqdm(loader, desc=f"Epoch {epoch+1}"):
            input_ids = input_ids.to(device)
            target_ids = target_ids.to(device)

            optimizer.zero_grad()
            logits = model(input_ids)['logits'].view(-1, model_cfg.vocab_size)
            loss = criterion(logits, target_ids.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); sched.step()

            step += 1
            if step % cfg['training']['log_every'] == 0:
                writer.add_scalar('Loss', loss.item(), step)
                writer.add_scalar('LR', optimizer.param_groups[0]['lr'], step)

            if step % cfg['training']['save_every'] == 0 and loss.item() < best:
                best = loss.item()
                torch.save(model.state_dict(), f"{log_dir}/best.pt")

            if step >= cfg['training']['max_steps']:
                break
        if step >= cfg['training']['max_steps']:
            break

    torch.save(model.state_dict(), f"{log_dir}/final.pt")
    writer.close()
    print("Training complete. Logs:", log_dir)

if __name__ == "__main__":
    train()