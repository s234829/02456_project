import math
import torch
from torch import nn


def attention(query, key, value):
    """
    Following notation from the course notebook and "The Annotated Transformer" (in references),  the input
    we deploy a Q, K, V attention mechanism. The input tensors ``query``, ``key``, and ``value`` have shape
    ``batch_size x head x sequence_length x dimension_k``. The query-key matrix product
    compares every query token with every key token. Dividing by
    ``sqrt(dimension_k)`` reduce softmax confidence. Mulplying the weights by values give contextual
    output vectors. We store in maps for later vizualisation.
    """ 

    dimensions_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(dimensions_k)
    p_attention = scores.softmax(dim=-1)
    return torch.matmul(p_attention, value), p_attention


class MultiHeadedAttention(nn.Module):
    """
    The course notebook's multi-head attention framework.

    Every head receives its own learned Query, Key, and Value projections. The
    heads run scaled dot-product attention in parallel. Outputs are joined
    back ``dimension_model`` vector. ``self.attention`` stores the attention maps produced by the latest
    forward pass, using shape ``batch_size x head x query_tokens x key_tokens``.
    """

    def __init__(self, head: int, dimension_model: int) -> None:
        """
        Build the four linear transformations used by multi-head attention.

        The first three linear layers turn input vectors into Query, Key, and
        Value vectors. The final linear layer mixes the concatenated outputs of
        every head. Splitting ``dimension_model`` into ``head`` equally sized parts gives
        each head its ``dimension_k`` dimensions.
        """
        super().__init__()
        self.dimension_k = dimension_model // head
        self.head = head
        self.linears = nn.ModuleList([nn.Linear(dimension_model, dimension_model) for _ in range(4)])
        self.attention = None

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        """
        Project Q, K, and V, then head, then concatenate, then project.
        """
        nbatches = query.size(0)
        query, key, value = [
            linear(tensor).view(nbatches, -1, self.head, self.dimension_k).transpose(1, 2)
            for linear, tensor in zip(self.linears, (query, key, value))
        ]
        x, self.attention = attention(query, key, value)
        x = x.transpose(1, 2).contiguous().view(nbatches, -1, self.head * self.dimension_k)
        return self.linears[-1](x)


class PositionalEncoding(nn.Module):
    """
    Add the notebook's deterministic sinusoidal position vectors to token vectors.

    """

    def __init__(self, dimension_model: int, max_len: int = 5000) -> None:
        """
        Create all sinusoidal position vectors once during model construction.

        """
        super().__init__()
        pos_encoding = torch.zeros(max_len, dimension_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dimension_model, 2) * -(math.log(10000.0) / dimension_model))
        pos_encoding[:, 0::2] = torch.sin(position * div_term)
        pos_encoding[:, 1::2] = torch.cos(position * div_term)
        pos_encoding = pos_encoding.unsqueeze(0)
        self.register_buffer('positional encoding', pos_encoding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add the position vectors needed by the current sequence length to input vectors."""
        return x + self.positional_encoding[:, :x.size(1)]


class TransformerEncoder(nn.Module):
    """
    Bidirectional Transformer encoder for query and passage vectors.
    """

    def __init__(
        self,
        n_layers: int,
        n_heads: int,
        embedding_dim: int, #same as dimension_model
        hidden_dim: int,
        feed_forward_dim: int,
        pooling: str = 'cls',
        max_sequence_length: int = 512,
    ) -> None:
        """
        Create the repeated Transformer layers using the course notation.

        """
        super().__init__()
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.feed_forward_dim = feed_forward_dim
        self.pooling = pooling
        self.max_sequence_length = max_sequence_length
        self.position = PositionalEncoding(embedding_dim, max_sequence_length)
        self.self_attention_layers = nn.ModuleList(
            [MultiHeadedAttention(n_heads, embedding_dim) for _ in range(n_layers)]
        )
        self.attention_norm_layers = nn.ModuleList([nn.LayerNorm(embedding_dim) for _ in range(n_layers)])
        self.feed_forward_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(embedding_dim, feed_forward_dim),
                    nn.GELU(),
                    nn.Linear(feed_forward_dim, embedding_dim),
                )
                for _ in range(n_layers)
            ]
        )
        self.feed_forward_norm_layers = nn.ModuleList([nn.LayerNorm(embedding_dim) for _ in range(n_layers)])
        self.attention_maps = []

    def pool(self, x: torch.Tensor) -> torch.Tensor:
        """
        Turn token vectors into one fixed-size vector per query or passage.
        """
        if self.pooling == 'cls':
            return x[:, 0, :]
        if self.pooling == 'max':
            return x.max(dim=1).values
        return x.mean(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode token embeddings and return one vector for every input sequence.
        """
        x = self.position(x)
        self.attention_maps = []
        
        for attention_layer, attention_norm, feed_forward, feed_forward_norm in zip(
            self.self_attention_layers,
            self.attention_norm_layers,
            self.feed_forward_layers,
            self.feed_forward_norm_layers,
        ):
            normalized_x = attention_norm(x)
            x = x + attention_layer(normalized_x, normalized_x, normalized_x)
            
            self.attention_maps.append(attention_layer.attn)
            
            normalized_x = feed_forward_norm(x)
            x = x + feed_forward(normalized_x)
        return self.pool(x)
