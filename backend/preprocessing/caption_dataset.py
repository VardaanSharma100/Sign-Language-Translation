import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
import os
from tqdm.auto import tqdm
from logs.caption_log import caption_logger

logger = caption_logger().get_logger()

class CaptionDataset(Dataset):
    def __init__(self,csv_path,vocab_path,keypoints_dir,max_len=128):
        try:
            self.data = pd.read_csv(csv_path)
        except FileNotFoundError:
            logger.error(f"CSV file not found at {csv_path}")
            self.data = pd.DataFrame()
            return
        except Exception as e:
            logger.error(f"Error reading CSV file at {csv_path}: {e}")
            self.data = pd.DataFrame()
            return
        
        self.data = self.data.dropna()
        self.keypoints_dir=keypoints_dir
        self.max_len=max_len

        self.word2idx={}
        try:
            with open(vocab_path,'r',encoding='utf-8') as f:
                for idx,line in enumerate(f):
                    word=line.strip()
                    self.word2idx[word]=int(idx)
            self.pad_id=self.word2idx["<pad>"]
            self.bos_id=self.word2idx["<bos>"]
            self.eos_id=self.word2idx["<eos>"]
            self.unk_id=self.word2idx["<unk>"]
        except FileNotFoundError:
            logger.error(f"Vocabulary file not found at {vocab_path}")
            self.word2idx = {}
        except Exception as e:
            logger.error(f"Error reading vocabulary file at {vocab_path}: {e}")
            self.word2idx = {}

        if not self.data.empty and 'VIDEO_NAME' in self.data.columns:
            tqdm.pandas(desc="Checking keypoint files")
            self.data['file_exists'] = self.data['VIDEO_NAME'].progress_apply(
                lambda vid: os.path.exists(os.path.join(self.keypoints_dir, f"{vid}.npy"))
            )
            self.data = self.data[self.data['file_exists']].reset_index(drop=True)
        else:
            logger.warning("DataFrame is empty or 'VIDEO_NAME' column is missing.")
            self.data = pd.DataFrame()

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self,idx):
        if idx >= len(self.data):
            raise IndexError("Index out of range")
            
        row=self.data.iloc[idx]
        video_name=row['VIDEO_NAME']
        sentence=row['SENTENCE']
        kp_path=f"{self.keypoints_dir}/{video_name}.npy"
        
        try:
            keypoints = np.load(kp_path)
        except FileNotFoundError:
            logger.error(f"Keypoints file not found: {kp_path}")
            return None
        except Exception as e:
            logger.error(f"Error loading keypoints file {kp_path}: {e}")
            return None

        keypoints=torch.tensor(keypoints,dtype=torch.float32)
        
        tokens=[self.bos_id]
        if isinstance(sentence, str):
            for word in sentence.strip().split():
                if word in self.word2idx:
                    tokens.append(self.word2idx[word])
                else:
                    tokens.append(self.unk_id)
        tokens.append(self.eos_id)
        tokens=tokens[:self.max_len]
        tokens=torch.tensor(tokens,dtype=torch.long)
        return {
            'video':video_name,
            'keypoints':keypoints,
            'ids':tokens
        }
