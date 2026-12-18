import math

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=10000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        length = x.size(1)
        return self.dropout(x + self.pe[:length].unsqueeze(0))


class LearnablePositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=200):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.position_embedding = nn.Embedding(max_len, d_model)
        self.max_len = max_len

    def forward(self, x):
        length = x.size(1)
        if length > self.max_len:
            raise ValueError(
                f"Sequence length {length} exceeds max_len {self.max_len}. "
                "Increase model.max_seq_len in config.yaml."
            )
        positions = torch.arange(length, device=x.device).unsqueeze(0)
        return self.dropout(x + self.position_embedding(positions))


class SequenceEncoder(nn.Module):
    def __init__(
        self,
        feature_dim,
        hidden_dim=None,
        encoder_type='transformer',
        num_layers=2,
        dropout=0.1,
        num_heads=4,
        max_seq_len=200,
        position_encoding='learnable',
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim or feature_dim
        self.encoder_type = encoder_type

        if encoder_type in {'transformer', 'sasrec'}:
            layer = nn.TransformerEncoderLayer(
                d_model=feature_dim,
                nhead=num_heads,
                dim_feedforward=self.hidden_dim,
                dropout=dropout,
                batch_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
            self.use_causal_mask = encoder_type == 'sasrec'
            if position_encoding == 'learnable':
                self.pos_encoder = LearnablePositionalEncoding(
                    feature_dim,
                    dropout=dropout,
                    max_len=max_seq_len,
                )
            elif position_encoding == 'sinusoidal':
                self.pos_encoder = SinusoidalPositionalEncoding(
                    feature_dim,
                    dropout=dropout,
                    max_len=max(10000, max_seq_len),
                )
            else:
                raise ValueError(f"Unsupported position_encoding: {position_encoding}")

        elif encoder_type == 'lstm':
            self.encoder = nn.LSTM(
                input_size=feature_dim,
                hidden_size=self.hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=False,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.proj = nn.Linear(self.hidden_dim, feature_dim)

        else:
            raise ValueError(f"Unsupported encoder_type: {encoder_type}")

    def forward(self, sequence_features, lengths=None):
        batch_size, seq_len, dim = sequence_features.size()

        if self.encoder_type in {'transformer', 'sasrec'}:
            x = self.pos_encoder(sequence_features)

            key_padding_mask = None
            if lengths is not None:
                positions = torch.arange(seq_len, device=x.device).unsqueeze(0)
                key_padding_mask = positions >= lengths.unsqueeze(1)

            causal_mask = None
            if self.use_causal_mask:
                causal_mask = torch.triu(
                    torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
                    diagonal=1,
                )

            encoded = self.encoder(
                x,
                mask=causal_mask,
                src_key_padding_mask=key_padding_mask,
            )
            if lengths is not None:
                last_idx = torch.clamp(lengths - 1, min=0).view(batch_size, 1, 1)
                last_idx = last_idx.expand(batch_size, 1, dim)
                user_rep = encoded.gather(dim=1, index=last_idx).squeeze(1)
            else:
                user_rep = encoded[:, -1, :]

        else:
            if lengths is not None:
                lengths_sorted, idx = torch.sort(lengths, descending=True)
                x_sorted = sequence_features.index_select(0, idx)
                packed = nn.utils.rnn.pack_padded_sequence(
                    x_sorted,
                    lengths_sorted.cpu(),
                    batch_first=True,
                    enforce_sorted=True,
                )
                _, (h_n, _) = self.encoder(packed)
                h_n = h_n[-1]
                _, inv_idx = torch.sort(idx)
                h_n = h_n.index_select(0, inv_idx)
            else:
                _, (h_n, _) = self.encoder(sequence_features)
                h_n = h_n[-1]

            user_rep = self.proj(h_n)

        return user_rep
