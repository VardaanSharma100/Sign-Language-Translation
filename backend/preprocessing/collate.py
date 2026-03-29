import torch
from torch.nn.utils.rnn import pad_sequence

def caption_collate_fn(batch):
    batch = [sample for sample in batch if sample is not None]
    if len(batch) == 0:
        return None

    all_ids = [sample['ids'] for sample in batch]
    batch_size = len(all_ids)
    
    max_len = max(seq.size(0) for seq in all_ids)

    decoder_input_ids = torch.full((batch_size, max_len), fill_value=0, dtype=torch.long)
    target_ids = torch.full((batch_size, max_len), fill_value=0, dtype=torch.long)

    for i, seq in enumerate(all_ids):
        length = seq.size(0)
        decoder_input_ids[i, :length] = seq
        if length > 1:
            target_ids[i, :length-1] = seq[1:]
        if length > 0:
            target_ids[i, length-1] = 0 

    tgt_key_padding_mask = decoder_input_ids.eq(0)

    keypoints_list = [sample['keypoints'].float() for sample in batch]
    encoder_feats = pad_sequence(keypoints_list, batch_first=True) 

  
    max_len_enc = encoder_feats.size(1)
    encoder_pad_mask = torch.zeros((batch_size, max_len_enc), dtype=torch.bool)
    
    for i, kp in enumerate(keypoints_list):
        actual_length = kp.size(0)
        if actual_length < max_len_enc:
            encoder_pad_mask[i, actual_length:] = True

    video_names = [sample['video'] for sample in batch]

    return {
        "decoder_input_ids": decoder_input_ids,
        "target_ids": target_ids,
        "tgt_key_padding_mask": tgt_key_padding_mask,
        "encoder_feats": encoder_feats,
        "encoder_pad_mask": encoder_pad_mask, 
        "video_names": video_names,
        "keypoints": keypoints_list
    }