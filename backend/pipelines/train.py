import torch
import torch.nn as nn
from torch.optim import AdamW,lr_scheduler
from tqdm import tqdm
from models import caption_model
from utils.caption_dataloader import get_dataloader
from pathlib import Path
import os
from logs.caption_log import caption_logger

logger = caption_logger().get_logger()

def train():
    start_epoch=0
    checkpoint_path = 'weights/caption_model.pth'
    best_val_loss = float('inf')
    
    try:
        if os.path.exists(checkpoint_path):
            logger.info("Resuming training from checkpoint")
            checkpoint=torch.load(checkpoint_path)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch=checkpoint['epoch'] + 1
            best_val_loss=checkpoint['best_val_loss']
            logger.info(f'Resuming from Epoch {start_epoch} with best val loss {best_val_loss:.4f}')
    except FileNotFoundError:
        logger.warning(f"Checkpoint file not found at {checkpoint_path}. Starting from scratch.")
    except Exception as e:
        logger.error(f"Error loading checkpoint: {e}")

    try:
        for epoch in range(start_epoch,num_epoch):
            model.train()
            running_loss=0.0
            loop=tqdm(train_loader,desc=f'Epoch {epoch+1}/{num_epoch}')
            for batch in loop:
                if batch is None:
                    logger.warning("Skipping a bad batch.")
                    continue
                decoder_input_ids=batch['decoder_input_ids'].to(device)
                target_ids=batch['target_ids'].to(device)
                encoder_feats=batch['encoder_feats'].to(device)
                encoder_pad_mask=batch['encoder_pad_mask'].to(device)
                optimizer.zero_grad()
                logits=model(encoder_feats,decoder_input_ids,encoder_pad_mask)
                loss=criterion(logits.view(-1,vocab_size),target_ids.view(-1))
                loss.backward()
                optimizer.step()

                running_loss+=loss.item()
                loop.set_postfix(loss=loss.item())

            model.eval()
            val_loss=0.0
            with torch.no_grad():
                for batch in tqdm(val_loader):
                    if batch is None:
                        logger.warning("Skipping a bad batch.")
                        continue
                    decoder_input_ids=batch['decoder_input_ids'].to(device)
                    target_ids=batch['target_ids'].to(device)
                    encoder_feats=batch['encoder_feats'].to(device)
                    encoder_pad_mask=batch['encoder_pad_mask'].to(device)
                    logits=model(encoder_feats,decoder_input_ids,encoder_pad_mask)
                    loss=criterion(logits.view(-1,vocab_size),target_ids.view(-1))
                    val_loss+=loss.item()
            
            if len(val_loader) == 0:
                logger.warning("Validation loader is empty. Skipping validation.")
                avg_val_loss = float('inf')
            else:
                avg_val_loss=val_loss/len(val_loader)
            logger.info(f"Epoch {epoch+1} validation loss: {avg_val_loss:.4f} | Best: {best_val_loss:.4f}")

            scheduler.step(avg_val_loss)

            if avg_val_loss < best_val_loss:
                best_val_loss=avg_val_loss
                try:
                    os.makedirs('weights',exist_ok=True)
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'best_val_loss': best_val_loss,
                    },checkpoint_path)
                    logger.info(f"Saved new best model to {checkpoint_path}")
                except Exception as e:
                    logger.error(f"Error saving checkpoint: {e}")
    except Exception as e:
        logger.error(f"An error occurred during training: {e}", exc_info=True)

if __name__=='__main__':
    try:
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {device}")
        batch_size=4
        num_workers=2
        learning_rate=3e-4
        num_epoch=1
        vocab_path=r'data\vocab.txt'
        csv_dir=Path('data\processed\labels')
        enc_feat_dim=285
        vocab_size=11922
        pad_id=0

        criterion=nn.CrossEntropyLoss(ignore_index=pad_id)
        model=caption_model(vocab_size=vocab_size,pad_id=pad_id,enc_feat_dim=enc_feat_dim).to(device)
        optimizer=AdamW(model.parameters(),lr=learning_rate,weight_decay=0.01)
        scheduler=lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=0.5,patience=2)

        train_loader,test_loader,val_loader=get_dataloader(csv_dir,vocab_path,keypoints_dir='data/processed/keypoints_npy',batch_size=batch_size,num_workers=num_workers)
        
        if train_loader is None or val_loader is None:
            logger.error("Dataloaders could not be created. Exiting.")
        else:
            train()
    except Exception as e:
        logger.critical(f"A critical error occurred in the main script: {e}", exc_info=True)

