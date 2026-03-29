from torch.utils.data import DataLoader
from preprocessing.caption_dataset import CaptionDataset
from preprocessing.collate import caption_collate_fn
from logs.caption_log import caption_logger
import os

logger = caption_logger().get_logger()

def get_dataloader(csv_dir,vocab_path,keypoints_dir,batch_size,num_workers):
    try:
        train_file_path=os.path.join(csv_dir,'train.csv')
        test_file_path=os.path.join(csv_dir,'test.csv')
        val_file_path=os.path.join(csv_dir,'val.csv')

        train_dataset=CaptionDataset(csv_path=train_file_path,vocab_path=vocab_path,keypoints_dir=keypoints_dir)
        if len(train_dataset) == 0:
            logger.warning("Training dataset is empty.")
        
        test_dataset=CaptionDataset(csv_path=test_file_path,vocab_path=vocab_path,keypoints_dir=keypoints_dir)
        if len(test_dataset) == 0:
            logger.warning("Test dataset is empty.")

        val_dataset=CaptionDataset(csv_path=val_file_path,vocab_path=vocab_path,keypoints_dir=keypoints_dir)
        if len(val_dataset) == 0:
            logger.warning("Validation dataset is empty.")

        train_loader=DataLoader(train_dataset,batch_size=batch_size,num_workers=num_workers,collate_fn=caption_collate_fn, shuffle=True)
        test_loader=DataLoader(test_dataset,batch_size=batch_size,num_workers=num_workers,collate_fn=caption_collate_fn)
        val_loader=DataLoader(val_dataset,batch_size=batch_size,num_workers=num_workers,collate_fn=caption_collate_fn)

        return train_loader,test_loader,val_loader
    except Exception as e:
        logger.error(f"Failed to create dataloaders: {e}", exc_info=True)
        return None, None, None
