from pathlib import Path
import os
import torch
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from tqdm import tqdm
import numpy as np

from models.caption_model import caption_model
from utils.caption_dataloader import get_dataloader
from logs.caption_log import caption_logger


logger = caption_logger().get_logger()

def evaluate(model, dataloader, device, pad_id):
   
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Evaluating'):
            if batch is None:
                logger.warning("Skipping a bad batch.")
                continue

            decoder_input_ids = batch['decoder_input_ids'].to(device)
            target_ids = batch['target_ids'].to(device)
            encoder_feats = batch['encoder_feats'].to(device)
            encoder_pad_mask = batch['encoder_pad_mask'].to(device)

            logits = model(encoder_feats, decoder_input_ids, encoder_pad_mask)
            
            preds = torch.argmax(logits, dim=-1)

            preds_flat = preds.view(-1)
            labels_flat = target_ids.view(-1)

            non_pad_mask = labels_flat != pad_id

            all_preds.extend(preds_flat[non_pad_mask].cpu().numpy())
            all_labels.extend(labels_flat[non_pad_mask].cpu().numpy())

    return all_preds, all_labels

if __name__ == '__main__':
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        csv_dir = Path('data/processed/labels')
        vocab_path = 'data/vocab.txt'
        keypoints_dir = 'data/processed/keypoints_npy'
        checkpoint_path = 'weights/caption_model.pth'
        batch_size = 4
        num_workers = 2
        vocab_size = 11922
        pad_id = 0
        enc_feat_dim = 285

        logger.info(f"Using device: {device}")

        _, test_loader, _ = get_dataloader(
            csv_dir,
            vocab_path,
            keypoints_dir=keypoints_dir,
            batch_size=batch_size,
            num_workers=num_workers
        )

        if test_loader is None:
            logger.error("Test dataloader could not be created. Exiting.")
            exit()

        logger.info(f"Loading model from {checkpoint_path}")
        model = caption_model(vocab_size=vocab_size, pad_id=pad_id, enc_feat_dim=enc_feat_dim)
        model.to(device)
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        logger.info("Model loaded successfully.")

        preds, labels = evaluate(model, test_loader, device, pad_id)

        accuracy = accuracy_score(labels, preds)
        logger.info(f"Overall Token Accuracy: {accuracy:.4f}")
        print(f"Overall Token Accuracy: {accuracy:.4f}")

    except FileNotFoundError:
        logger.error(f"Checkpoint file not found at {checkpoint_path}. Please train the model first.")
    except Exception as e:
        logger.critical(f"A critical error occurred during evaluation: {e}", exc_info=True)
