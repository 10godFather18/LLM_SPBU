import torch
from llama3_model import Llama3Model, LlamaConfig

def test_llama_model():
    config = LlamaConfig(
        vocab_size=1000,
        hidden_size=128,
        intermediate_size=384,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        seq_len=32
    )
    
    model = Llama3Model(config)

    input_ids = torch.randint(0, config.vocab_size, (1, config.seq_len))
    
    model.eval()
    with torch.no_grad():
        outputs = model(input_ids)
        logits = outputs['logits']
    
    print(f"Forward pass: logits shape = {logits.shape}")
    print(f"Logits range: [{logits.min().item():.6f}, {logits.max().item():.6f}]")
    print(f"Contains NaN: {torch.isnan(logits).any().item()}")
    
    model.train()
    outputs = model(input_ids)
    logits = outputs['logits']
    loss = torch.mean(logits)
    loss.backward()
    
    total_params = sum(p.numel() for p in model.parameters())
    params_with_grad = sum(p.numel() for p in model.parameters() if p.grad is not None)
    
    print(f"Backward pass: loss = {loss.item():.6f}")
    print(f"Parameters with gradients: {params_with_grad}/{total_params}")
    
    return model, config

if __name__ == "__main__":
    model, config = test_llama_model()