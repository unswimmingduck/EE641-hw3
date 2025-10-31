import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
import argparse

from model import Seq2SeqTransformer
from dataset import create_dataloaders, get_vocab_size
from attention import create_causal_mask

BOS_TOKEN = 11

def _register_hooks(model, store):
    hooks = []
    def mk(name, lst):
        def hook(module, inp, out):
            lst.append({'layer': name, 'attn': out[1].detach().cpu()})  # [b,h,q,k]
        return hook
    for i, l in enumerate(model.enc):
        hooks.append(l.self_attn.register_forward_hook(mk(f'enc_self_L{i}', store['enc'])))
    for i, l in enumerate(model.dec):
        hooks.append(l.self_attn.register_forward_hook(mk(f'dec_self_L{i}', store['dec_self'])))
    for i, l in enumerate(model.dec):
        hooks.append(l.cross_attn.register_forward_hook(mk(f'cross_L{i}', store['cross'])))
    return hooks

def extract_attention(model, loader, device, num_samples=64):
    model.eval()
    store = {'enc': [], 'dec_self': [], 'cross': []}
    hooks = _register_hooks(model, store)
    xs, ys = [], []
    n = 0
    with torch.no_grad():
        for batch in loader:
            if n >= num_samples: break
            x = batch['input'].to(device)
            y = batch['target'].to(device)
            bos = torch.full((y.size(0), 1), BOS_TOKEN, dtype=torch.long, device=device)
            dec_in = torch.cat([bos, y[:, :-1]], dim=1)
            tgt_mask = create_causal_mask(dec_in.size(1), device=device)
            _ = model(x, dec_in, tgt_mask=tgt_mask)
            take = min(x.size(0), num_samples - n)
            xs.extend(x[:take].cpu().numpy()); ys.extend(y[:take].cpu().numpy())
            n += take
    for h in hooks: h.remove()
    store['inputs'] = xs; store['targets'] = ys
    return store

def _plot_heads(attn_bh_qk, title, save_path):
    A = attn_bh_qk.mean(dim=0)  # [h,q,k]
    H = A.shape[0]
    cols = (H + 1) // 2
    rows = 2 if H > 1 else 1
    fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4*rows))
    axes = np.array(axes).reshape(-1)
    for h in range(H):
        ax = axes[h]
        im = ax.imshow(A[h], aspect='auto', vmin=0, vmax=1)
        ax.set_title(f'Head {h+1}')
        ax.set_xlabel('Key pos'); ax.set_ylabel('Query pos')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    for i in range(H, len(axes)): axes[i].axis('off')
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)

def evaluate_model(model, loader, device):
    model.eval(); c = 0; t = 0
    with torch.no_grad():
        for batch in loader:
            x = batch['input'].to(device)
            y = batch['target'].to(device)
            pred = model.generate(x, max_len=y.size(1) + 1)    
            pred = pred[:, 1:1 + y.size(1)]                
            m = (pred == y).all(dim=1)
            c += m.sum().item(); t += y.size(0)
    return c / max(1, t)

def ablation_study(model, loader, device, out_dir):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    base = evaluate_model(model, loader, device)
    results = {'baseline': base, 'heads': {}}

    def zero_slice(linear, head_idx, d_k):
        s, e = head_idx * d_k, (head_idx + 1) * d_k
        saved = linear.weight[:, s:e].detach().clone()
        linear.weight[:, s:e] = 0.0
        return saved, s, e

    with torch.no_grad():
        # enc self
        for li, layer in enumerate(model.enc):
            d_k = layer.self_attn.d_k
            for hi in range(layer.self_attn.num_heads):
                saved, s, e = zero_slice(layer.self_attn.W_o, hi, d_k)
                acc = evaluate_model(model, loader, device)
                layer.self_attn.W_o.weight[:, s:e] = saved
                results['heads'][f'enc_self_L{li}_H{hi}'] = acc
        # dec self
        for li, layer in enumerate(model.dec):
            d_k = layer.self_attn.d_k
            for hi in range(layer.self_attn.num_heads):
                saved, s, e = zero_slice(layer.self_attn.W_o, hi, d_k)
                acc = evaluate_model(model, loader, device)
                layer.self_attn.W_o.weight[:, s:e] = saved
                results['heads'][f'dec_self_L{li}_H{hi}'] = acc
        # cross
        for li, layer in enumerate(model.dec):
            d_k = layer.cross_attn.d_k
            for hi in range(layer.cross_attn.num_heads):
                saved, s, e = zero_slice(layer.cross_attn.W_o, hi, d_k)
                acc = evaluate_model(model, loader, device)
                layer.cross_attn.W_o.weight[:, s:e] = saved
                results['heads'][f'cross_L{li}_H{hi}'] = acc

    with open(out_dir/'ablation_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    drops = {k: results['baseline'] - v for k, v in results['heads'].items()}
    ranking = sorted(drops.items(), key=lambda kv: kv[1], reverse=True)
    with open(out_dir/'head_importance_ranking.json', 'w') as f:
        json.dump(ranking, f, indent=2)

    frac = None
    if drops:
        prunable = sum(1 for d in drops.values() if d < 0.01 + 1e-9)  # <1% drop 可裁剪
        frac = prunable / len(drops)
    with open(out_dir/'summary.json', 'w') as f:
        json.dump({'baseline_acc': base, 'prunable_fraction@<0.01drop': frac}, f, indent=2)

    return results

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-path', required=True)
    ap.add_argument('--data-dir', default='data')
    ap.add_argument('--output-dir', default='results')
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--num-samples', type=int, default=100)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    vocab = get_vocab_size()
    model = Seq2SeqTransformer(vocab_size=vocab, d_model=128, num_heads=4,
                               num_encoder_layers=2, num_decoder_layers=2, d_ff=512).to(args.device)
    model.load_state_dict(torch.load(args.model_path, map_location=args.device))

    _, _, test_loader = create_dataloaders(args.data_dir, args.batch_size)
    out_dir = Path(args.output_dir)
    (out_dir/'attention_patterns').mkdir(parents=True, exist_ok=True)
    (out_dir/'head_analysis').mkdir(parents=True, exist_ok=True)

    attn = extract_attention(model, test_loader, args.device, args.num_samples)
    if attn['enc']:      _plot_heads(attn['enc'][0]['attn'],      'Encoder Self-Attn L0', out_dir/'attention_patterns'/'enc_L0.png')
    if attn['dec_self']: _plot_heads(attn['dec_self'][0]['attn'], 'Decoder Self-Attn L0', out_dir/'attention_patterns'/'dec_self_L0.png')
    if attn['cross']:    _plot_heads(attn['cross'][0]['attn'],    'Cross-Attn L0',        out_dir/'attention_patterns'/'cross_L0.png')

    ablation_study(model, test_loader, args.device, out_dir/'head_analysis')

    print(f"Analysis complete. See {out_dir}/attention_patterns and {out_dir}/head_analysis")

if __name__ == '__main__':
    main()
