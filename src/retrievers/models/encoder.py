import math
import torch
from torch import nn
import transformers


def attention(query, key, value, mask=None):
    d_k = query.size(-1) # dimension of the key vectors
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    
    attention_weights = scores.softmax(dim=-1) # computing weights for each query vector over all key vectors
    
    return attention_weights, torch.matmul(attention_weights, value) # 


class MultiHeadedAttention(nn.Module):
    def __init__(self, head, d_model):
        super().__init__()

        self.head = head 
        self.d_k = d_model // head
        self.linears = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(4)])
        self.attention = None

    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)

        query, key, value = [
            linear(x).view(batch_size, -1, self.head, self.d_k).transpose(1, 2)
            for linear, x in zip(self.linears, (query, key, value))
        ]

        self.attention, x = attention(query, key, value)
        if mask is not None:
            mask = mask.unsqueeze(1).unsqueeze(2)

        self.attention, x = attention(query, key, value, mask=mask)  # masking ensures padding is not calculated in attention weights
        
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.head * self.d_k)

        return self.linears[-1](x)


class PositionalEncoding(nn.Module):
    """ Orders the vector position so that we know the order they appear in"""
    def __init__(self, d_model, max_length=512):
        super().__init__()

        pe = torch.zeros(max_length, d_model)
        position = torch.arange(max_length).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class FeedForward(nn.Module):
    """ Forwards the output of the attention layer through a feed forward network"""
    def __init__(self, d_model, d_ff):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x):
        return self.net(x)


class TransformerEncoder(nn.Module):
    def __init__(
        self,
        n_layers=6,
        n_heads=4,
        embedding_dim=128,
        feed_forward_dim=768,
        max_length=512,
    ):
        super().__init__()

        self.tokenizer = transformers.AutoTokenizer.from_pretrained('distilgpt2') # BPE tokenizer called
        self.tokenizer.pad_token = self.tokenizer.eos_token # Use PAD to aling batch size and EOS to mark end of sentence

        self.embedding = nn.Embedding(len(self.tokenizer), embedding_dim) # embedding model that suit BPE
        self.position = PositionalEncoding(embedding_dim, max_length)

        self.attention_layers = nn.ModuleList([MultiHeadedAttention(n_heads, embedding_dim) for _ in range(n_layers)])

        self.attention_norms = nn.ModuleList([nn.LayerNorm(embedding_dim) for _ in range(n_layers)])

        self.feed_forwards = nn.ModuleList([FeedForward(embedding_dim, feed_forward_dim) for _ in range(n_layers)])

        self.feed_forward_norms = nn.ModuleList([nn.LayerNorm(embedding_dim) for _ in range(n_layers)])

        self.attention_maps = []

    def preprocess(self, texts):
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.position.pe.size(1),
            return_tensors="pt",
        )

        token_ids = inputs["input_ids"].to(self.embedding.weight.device)
        mask = inputs["attention_mask"].to(self.embedding.weight.device)

        return self.embedding(token_ids), mask

    def pool(self, x, mask):
        mask = mask.unsqueeze(-1)
        return (x * mask).sum(dim=1) / mask.sum(dim=1)
    

    def forward(self, texts):
        x, mask = self.preprocess(texts)
        x = self.position(x)

        self.attention_maps = []

        for attention_layer, attention_norm, feed_forward, feed_forward_norm in zip(
            self.attention_layers,
            self.attention_norms,
            self.feed_forwards,
            self.feed_forward_norms,
        ):
            normalized_x = attention_norm(x)

            x = x + attention_layer(
                normalized_x,
                normalized_x,
                normalized_x,
                mask,
            )

            x = x + feed_forward(feed_forward_norm(x))

            self.attention_maps.append(attention_layer.attention)

        return self.pool(x, mask)

