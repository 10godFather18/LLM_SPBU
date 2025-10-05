import torch
import yaml
from llama3_model import Llama3Model, LlamaConfig

def load_checkpoint(path, device='cpu'):
    ckpt = torch.load(path, map_location=device)
    return ckpt

def build_model_from_ckpt(path, device='cpu'):
    ckpt = load_checkpoint(path, device)
    cfg = ckpt['config']
    m = cfg['model']
    model_cfg = LlamaConfig(
        vocab_size=m['vocab_size'],
        hidden_size=m['hidden_size'],
        intermediate_size=m['intermediate_size'],
        n_layers=m['n_layers'],
        n_heads=m['n_heads'],
        n_kv_heads=m['n_kv_heads'],
        seq_len=m['seq_len'],
        norm_eps=m['norm_eps']
    )
    model = Llama3Model(model_cfg)
    model.load_state_dict(ckpt['model_state_dict'])
    return model.to(device)

def validate(model, device='cpu', samples=10):
    model.eval()
    vocab = model.head.weight.size(0)
    seq = model.embed.num_embeddings
    loss_f = torch.nn.CrossEntropyLoss()
    total=0
    for i in range(samples):
        x = torch.randint(0, vocab, (1, seq)).to(device)
        y = torch.randint(0, vocab, (1, seq)).to(device)
        logits = model(x)['logits'].view(-1, vocab)
        total += loss_f(logits, y.view(-1)).item()
    print(f"Avg loss: {total/samples:.4f}")