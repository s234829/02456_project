from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

sns.set_theme()


def plot_attention_map(attention_map, queries_labels, keys_labels, ax=None, color_bar=True):
    """
    Plot a two-dimensional Q-to-K attention matrix using course notation.

    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    else:
        fig = plt.gcf()
    
    image = ax.imshow(attention_map, cmap=sns.color_palette('viridis', as_cmap=True))
    
    ax.grid(False)
    ax.set_ylabel('$\\mathbf{Q}$ (token attending)')
    ax.set_xlabel('$\\mathbf{K}$ (token receiving attention)')
    ax.set_yticks(np.arange(len(queries_labels)))
    ax.set_yticklabels(queries_labels)
    ax.set_xticks(np.arange(len(keys_labels)))
    ax.set_xticklabels(keys_labels)
    
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
    
    if color_bar:
        fig.colorbar(image, fraction=0.02, pad=0.04)
    
    fig.tight_layout()
    
    return image


def visualize_attention_maps(encoder, tokens, output_directory='outputs/attention_maps'):
    """
    Save the first batch item's self-attention maps for all encoder layers.

    """
    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)

    for layer_number, layer_attention in enumerate(encoder.attention_maps):
        attention_by_head = layer_attention[0].detach().cpu()
        h = attention_by_head.shape[0]
        
        fig, axes = plt.subplots(ncols=h + 1, figsize=(4 * (h + 1), 4), dpi=300)
        
        # Plot every individual Query-to-Key attention map.
        for head_number, ax in enumerate(axes[:-1]):
            plot_attention_map(attention_by_head[head_number], tokens, tokens, ax=ax, color_bar=False)
            ax.set_title(f'Layer {layer_number}, head {head_number}')
        mean_attention = attention_by_head.mean(dim=0)
        image = plot_attention_map(mean_attention, tokens, tokens, ax=axes[-1], color_bar=False)
        
        axes[-1].set_title(f'Layer {layer_number}, mean heads')
        
        fig.colorbar(image, ax=axes, fraction=0.02, pad=0.04, label='Attention weight')
        fig.tight_layout()
        fig.savefig(output_path / f'layer_{layer_number}_attention.png')
        
        plt.close(fig)
