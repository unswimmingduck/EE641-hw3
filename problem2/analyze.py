"""
Extrapolation analysis for different positional encoding strategies.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
import argparse
from tqdm import tqdm

from model import create_model
from dataset import create_extrapolation_loader
from positional_encoding import visualize_positional_encoding


def evaluate_extrapolation(model, data_dir, test_lengths, device, batch_size=32):
    model.eval()
    results = {}

    for length in test_lengths:
        print(f"Testing on length {length}...")
        dataloader = create_extrapolation_loader(data_dir, length, batch_size)

        correct = 0
        total = 0
        with torch.no_grad():
            for batch in tqdm(dataloader, desc=f"Length {length}"):
                sequences = batch['sequence'].to(device)
                labels = batch['label'].to(device)
                masks = batch['mask'].to(device)

                logits = model(sequences, masks)      # [B,2]
                predictions = logits.argmax(dim=1)
                correct += (predictions == labels).sum().item()
                total += labels.size(0)

        accuracy = correct / total
        results[length] = accuracy
        print(f"  Accuracy: {accuracy:.2%}")

    return results


def plot_extrapolation_curves(all_results, save_path):
    plt.figure(figsize=(10, 6))
    styles = {
        'sinusoidal': {'color': 'blue', 'marker': 'o', 'linestyle': '-'},
        'learned':    {'color': 'red',  'marker': 's', 'linestyle': '--'},
        'none':       {'color': 'gray', 'marker': '^', 'linestyle': ':'}
    }
    for encoding_type, results in all_results.items():
        lengths = sorted(results.keys())
        accuracies = [results[l] for l in lengths]
        style = styles[encoding_type]
        plt.plot(lengths, accuracies, label=encoding_type.capitalize(),
                 color=style['color'], marker=style['marker'],
                 linestyle=style['linestyle'], markersize=7, linewidth=2)

    plt.axvspan(8, 16, alpha=0.2, color='green', label='Training Range')
    plt.xlabel('Sequence Length'); plt.ylabel('Accuracy')
    plt.title('Length Extrapolation Performance'); plt.legend(); plt.grid(True, alpha=0.3)
    plt.xlim(0, 270); plt.ylim(0, 1.05)
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close()
    print(f"Saved extrapolation curves to {save_path}")


def visualize_learned_positions(model_path, output_dir, max_positions=128):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = create_model(encoding_type='learned')
    model.load_state_dict(torch.load(model_path, map_location='cpu'))

    pos_encoding = model.pos_encoding  # LearnedPositionalEncoding
    if hasattr(pos_encoding, 'position_embeddings'):
        W = pos_encoding.position_embeddings.weight.detach().cpu().numpy()  # [max_len, d]
    else:
        raise RuntimeError("Model does not have learned position embeddings.")

    V = W[:max_positions, :]

    plt.figure(figsize=(12, 6))
    im = plt.imshow(V, aspect='auto')
    plt.xlabel('Embedding Dimension'); plt.ylabel('Position Index')
    plt.title('Learned Position Embeddings')
    plt.colorbar(im)
    save_path = output_dir / 'learned_position_embeddings.png'
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close()
    print(f"Saved position embeddings visualization to {save_path}")


def compare_position_encodings(output_dir, d_model=128, max_len=128):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    from positional_encoding import (
        SinusoidalPositionalEncoding,
        LearnedPositionalEncoding,
        NoPositionalEncoding
    )

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Sinusoidal
    sinusoidal = SinusoidalPositionalEncoding(d_model, max_len)
    sin_encoding = visualize_positional_encoding(sinusoidal, max_len, d_model)
    im1 = axes[0].imshow(sin_encoding[:50, :50], cmap='RdBu_r', aspect='auto')
    axes[0].set_title('Sinusoidal'); axes[0].set_xlabel('Dim'); axes[0].set_ylabel('Pos'); fig.colorbar(im1, ax=axes[0])

    # Learned (init)
    learned = LearnedPositionalEncoding(d_model, max_len)
    learned_encoding = visualize_positional_encoding(learned, max_len, d_model)
    im2 = axes[1].imshow(learned_encoding[:50, :50], cmap='RdBu_r', aspect='auto')
    axes[1].set_title('Learned (Init)'); axes[1].set_xlabel('Dim'); axes[1].set_ylabel('Pos'); fig.colorbar(im2, ax=axes[1])

    # None
    no_encoding = NoPositionalEncoding(d_model, max_len)
    none_encoding = visualize_positional_encoding(no_encoding, max_len, d_model)
    im3 = axes[2].imshow(none_encoding[:50, :50], cmap='RdBu_r', aspect='auto')
    axes[2].set_title('No Encoding'); axes[2].set_xlabel('Dim'); axes[2].set_ylabel('Pos'); fig.colorbar(im3, ax=axes[2])

    plt.suptitle('Positional Encoding Comparison'); plt.tight_layout()
    save_path = output_dir / 'encoding_comparison.png'
    plt.savefig(save_path, dpi=150); plt.close()
    print(f"Saved encoding comparison to {save_path}")


def main():
    parser = argparse.ArgumentParser(description='Analyze extrapolation performance')
    parser.add_argument('--data-dir', default='data', help='Data directory')
    parser.add_argument('--results-dir', default='results', help='Results directory')
    parser.add_argument('--output-dir', default='results/extrapolation',
                        help='Output directory for analysis')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--test-lengths', type=int, nargs='+',
                        default=[8, 12, 16, 32, 64, 128, 256],
                        help='Sequence lengths to test')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    encoding_types = ['sinusoidal', 'learned', 'none']
    all_results = {}

    for encoding_type in encoding_types:
        print(f"\n{'='*50}\nTesting {encoding_type} encoding\n{'='*50}")
        model_path = Path(args.results_dir) / encoding_type / 'best_model.pth'
        if not model_path.exists():
            print(f"Model not found at {model_path}, skipping...")
            continue

        model = create_model(encoding_type=encoding_type).to(args.device)
        model.load_state_dict(torch.load(model_path, map_location=args.device))

        results = evaluate_extrapolation(model, args.data_dir, args.test_lengths, args.device, args.batch_size)
        all_results[encoding_type] = results

    with open(out_dir / 'extrapolation_results.json', 'w') as f:
        json.dump(all_results, f, indent=2)

    plot_extrapolation_curves(all_results, out_dir / 'extrapolation_curves.png')

    learned_model_path = Path(args.results_dir) / 'learned' / 'best_model.pth'
    if learned_model_path.exists():
        visualize_learned_positions(learned_model_path, out_dir, max_positions=128)

    compare_position_encodings(out_dir / 'encoding_comparison')

    print(f"\nAnalysis complete! Results saved to {out_dir}")


if __name__ == '__main__':
    main()
