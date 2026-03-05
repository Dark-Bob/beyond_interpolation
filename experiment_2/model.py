"""
Transformer model for the symbolic operator benchmark.

Encoder-decoder architecture:
- Encoder processes input numbers (a, b, c, d, u)
- Decoder generates symbolic derivation autoregressively
"""

import torch
import torch.nn as nn


class SimpleTransformer(nn.Module):
    def __init__(self, vocab_size, pad_id=0, embedding_dim=64, num_heads=4,
                 num_layers=2, feedforward_dim=128, dropout=0.1, max_seq_len=50):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.pad_id = pad_id
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.pos_embedding = nn.Embedding(max_seq_len, embedding_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim, nhead=num_heads,
            dim_feedforward=feedforward_dim, dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embedding_dim, nhead=num_heads,
            dim_feedforward=feedforward_dim, dropout=dropout, batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

        self.output_projection = nn.Linear(embedding_dim, vocab_size)

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode(self, src):
        """Encode source sequence, returning memory and padding mask."""
        src_emb = self.embedding(src) * (self.embedding_dim ** 0.5)
        src_pos = torch.arange(src.size(1), device=src.device).unsqueeze(0)
        src_emb = src_emb + self.pos_embedding(src_pos)
        src_pad_mask = (src == self.pad_id)
        memory = self.encoder(src_emb, src_key_padding_mask=src_pad_mask)
        return memory, src_pad_mask

    def decode(self, tgt, memory, memory_key_padding_mask=None):
        """Decode target sequence given encoder memory."""
        tgt_emb = self.embedding(tgt) * (self.embedding_dim ** 0.5)
        tgt_pos = torch.arange(tgt.size(1), device=tgt.device).unsqueeze(0)
        tgt_emb = tgt_emb + self.pos_embedding(tgt_pos)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(
            tgt.size(1), device=tgt.device)
        tgt_pad_mask = (tgt == self.pad_id)
        output = self.decoder(
            tgt_emb, memory, tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_pad_mask,
            memory_key_padding_mask=memory_key_padding_mask)
        return self.output_projection(output)

    def forward(self, src, tgt):
        """Full forward pass for training."""
        memory, src_pad_mask = self.encode(src)
        return self.decode(tgt, memory, memory_key_padding_mask=src_pad_mask)

    @torch.no_grad()
    def generate(self, src, sos_id, eos_id, max_len=25):
        """Autoregressive generation."""
        self.eval()
        batch_size, device = src.size(0), src.device
        memory, src_pad_mask = self.encode(src)

        generated = torch.full((batch_size, 1), sos_id, dtype=torch.long, device=device)
        for _ in range(max_len):
            logits = self.decode(generated, memory, memory_key_padding_mask=src_pad_mask)
            next_token = logits[:, -1, :].argmax(dim=-1)
            generated = torch.cat([generated, next_token.unsqueeze(1)], dim=1)
            if (next_token == eos_id).all():
                break
        return generated

    def get_hidden_states(self, src, tgt):
        """Return hidden states at each layer for mechanistic analysis.

        Returns dict mapping layer names to tensors of shape (batch, seq, dim).
        """
        states = {}

        # Encoder
        src_emb = self.embedding(src) * (self.embedding_dim ** 0.5)
        src_pos = torch.arange(src.size(1), device=src.device).unsqueeze(0)
        src_emb = src_emb + self.pos_embedding(src_pos)
        src_pad_mask = (src == self.pad_id)

        states['encoder_embedding'] = src_emb.detach()

        x = src_emb
        for i, layer in enumerate(self.encoder.layers):
            x = layer(x, src_key_padding_mask=src_pad_mask)
            states[f'encoder_layer_{i}'] = x.detach()

        memory = x

        # Decoder
        tgt_emb = self.embedding(tgt) * (self.embedding_dim ** 0.5)
        tgt_pos = torch.arange(tgt.size(1), device=tgt.device).unsqueeze(0)
        tgt_emb = tgt_emb + self.pos_embedding(tgt_pos)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(
            tgt.size(1), device=tgt.device)
        tgt_pad_mask = (tgt == self.pad_id)

        states['decoder_embedding'] = tgt_emb.detach()

        x = tgt_emb
        for i, layer in enumerate(self.decoder.layers):
            x = layer(x, memory, tgt_mask=tgt_mask,
                      tgt_key_padding_mask=tgt_pad_mask,
                      memory_key_padding_mask=src_pad_mask)
            states[f'decoder_layer_{i}'] = x.detach()

        return states


class MLPBaseline(nn.Module):
    """MLP baseline: predicts chain from numeric input (a, b, c, d, u)."""

    def __init__(self, num_classes, input_dim=5, hidden_dim=256, num_hidden=3):
        super().__init__()
        layers = [nn.Linear(input_dim, hidden_dim), nn.ReLU()]
        for _ in range(num_hidden - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.ReLU()])
        layers.append(nn.Linear(hidden_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x.float())
