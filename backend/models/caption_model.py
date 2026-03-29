import torch
import torch.nn as nn

class caption_model(nn.Module):
    def __init__(self, vocab_size, pad_id, d_model=256, nhead=8,
                 num_encoder_layers=4, num_decoder_layers=4, dropout=0.1,
                 max_src_len=2048, max_tgt_len=256, enc_feat_dim=285):
        super().__init__()
        self.vocab_size = vocab_size
        self.pad_id = pad_id
        self.d_model = d_model
        self.max_tgt_len = max_tgt_len

        self.enc_proj = nn.Linear(enc_feat_dim, d_model)
        self.enc_pos = nn.Embedding(max_src_len, d_model)
        self.tok_embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.dec_pos = nn.Embedding(max_tgt_len, d_model)

        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                                   dim_feedforward=4*d_model,
                                                   dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        decoder_layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead,
                                                   dim_feedforward=4*d_model,
                                                   dropout=dropout, batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)

        self.out = nn.Linear(d_model, vocab_size)
        self.drop = nn.Dropout(dropout)
        self.enc_norm = nn.LayerNorm(d_model)
        self.dec_norm = nn.LayerNorm(d_model)

    def _causal_mask(self, L, device):
        m = torch.full((L, L), float("-inf"), device=device)
        return torch.triu(m, diagonal=1)

    def forward(self, encoder_feats, decoder_input_ids, encoder_pad_mask=None):
        device = decoder_input_ids.device
        B, S, _ = encoder_feats.size()
        B2, L = decoder_input_ids.size()

        pos_ids = torch.arange(S, device=device).unsqueeze(0).expand(B, S)
        enc = self.enc_proj(encoder_feats) + self.enc_pos(pos_ids)
        enc = self.enc_norm(enc)
        enc = self.drop(enc)
        memory = self.encoder(enc, src_key_padding_mask=encoder_pad_mask)

        pos = torch.arange(L, device=device).unsqueeze(0).expand(B2, L)
        dec = self.tok_embed(decoder_input_ids) + self.dec_pos(pos)
        dec = self.dec_norm(dec)
        dec = self.drop(dec)

        tgt_mask = self._causal_mask(L, device)
        tgt_key_padding_mask = decoder_input_ids.eq(self.pad_id)

        dec_out = self.decoder(
            tgt=dec, memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=encoder_pad_mask
        )
        dec_out = self.drop(dec_out)
        logits = self.out(dec_out)
        return logits