import torch
import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path
import os
from dotenv import load_dotenv

from models import caption_model
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


LIP_LMS_IDX = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    291, 409, 270, 269, 267, 0, 37, 39, 40, 185
]
POSE_DIM = 33 * 3
HAND_DIM = 21 * 3
LIP_DIM = len(LIP_LMS_IDX) * 3
TOTAL_DIM = POSE_DIM + (2 * HAND_DIM) + LIP_DIM

TARGET_FPS = 12.0
LOW_CONF_THRESH = 0.10


def clamp01(v: float) -> float:
    if v < 0.0:
        return 0.0
    if v > 1.0:
        return 1.0
    return v


def pose_to_xyc(pose_landmarks) -> np.ndarray:
    out = np.zeros((33, 3), dtype=np.float32)
    if pose_landmarks is None:
        return out.reshape(-1)
    for i, lm in enumerate(pose_landmarks.landmark[:33]):
        x = clamp01(float(lm.x))
        y = clamp01(float(lm.y))
        conf = float(getattr(lm, "visibility", 0.0))
        if conf < LOW_CONF_THRESH:
            out[i] = (0.0, 0.0, 0.0)
        else:
            out[i] = (x, y, conf)
    return out.reshape(-1)


def hand_to_xyc(hand_landmarks) -> np.ndarray:
    out = np.zeros((21, 3), dtype=np.float32)
    if hand_landmarks is None:
        return out.reshape(-1)
    for i, lm in enumerate(hand_landmarks.landmark[:21]):
        x = clamp01(float(lm.x))
        y = clamp01(float(lm.y))
        out[i] = (x, y, 1.0)
    return out.reshape(-1)


def lips_to_xyc(face_landmarks) -> np.ndarray:
    out = np.zeros((len(LIP_LMS_IDX), 3), dtype=np.float32)
    if face_landmarks is None:
        return out.reshape(-1)
    lms = face_landmarks.landmark
    for j, idx in enumerate(LIP_LMS_IDX):
        lm = lms[idx]
        x = clamp01(float(lm.x))
        y = clamp01(float(lm.y))
        out[j] = (x, y, 1.0)
    return out.reshape(-1)


def extract_keypoints_from_video(video_path: Path):
    mp_holistic = mp.solutions.holistic

    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        refine_face_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        enable_segmentation=False
    ) as holistic:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"Error: Could not open video {video_path}")
            return None

        src_fps = cap.get(cv2.CAP_PROP_FPS)
        if not src_fps or src_fps <= 1e-3:
            src_fps = 30.0
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        duration = (frame_count / src_fps) if frame_count and frame_count > 0 else 0.0

        dt = 1.0 / TARGET_FPS
        est_samples = int(max(1, duration * TARGET_FPS)) + 2
        buf = np.zeros((est_samples, TOTAL_DIM), dtype=np.float32)

        next_t = 0.0
        t_idx = 0
        i = 0

        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break

            t = i / src_fps
            if t + 1e-9 >= next_t:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                frame_rgb.flags.writeable = False
                results = holistic.process(frame_rgb)
                frame_rgb.flags.writeable = True

                pose_vec = pose_to_xyc(results.pose_landmarks)
                left_vec = hand_to_xyc(results.left_hand_landmarks)
                right_vec = hand_to_xyc(results.right_hand_landmarks)
                lips_vec = lips_to_xyc(results.face_landmarks)

                if t_idx >= buf.shape[0]:
                    grow = max(2, int(buf.shape[0] * 0.25))
                    new_buf = np.zeros((buf.shape[0] + grow, TOTAL_DIM), dtype=np.float32)
                    new_buf[:buf.shape[0]] = buf
                    buf = new_buf

                buf[t_idx, :] = np.concatenate([pose_vec, left_vec, right_vec, lips_vec], axis=0)
                t_idx += 1
                next_t += dt

            i += 1

        cap.release()

    if t_idx == 0:
        print("Warning: No keypoints were extracted from the video.")
        return None

    arr = buf[:t_idx].copy()
    return torch.from_numpy(arr)


def greedy_decode(model, keypoints, device, bos_id, eos_id, pad_id=0, max_len=128, temperature=1.0):
    model.eval()
    with torch.no_grad():
        keypoints = keypoints.unsqueeze(0).to(device)
        print(f"[DEBUG] Keypoints shape: {keypoints.shape}")
        print(f"[DEBUG] Keypoints stats - min: {keypoints.min().item():.3f}, max: {keypoints.max().item():.3f}, mean: {keypoints.mean().item():.3f}")

        input_ids = torch.tensor([[bos_id]], dtype=torch.long, device=device)
        generated_tokens = []

        for step in range(max_len):
            encoder_pad_mask = torch.zeros(1, keypoints.size(1), dtype=torch.bool, device=device)

            logits = model(keypoints, input_ids, encoder_pad_mask)
            next_token_logits = logits[:, -1, :] / temperature
            
            if step < 5: 
                print(f"[DEBUG Step {step}] Logits shape: {next_token_logits.shape}, min: {next_token_logits.min().item():.3f}, max: {next_token_logits.max().item():.3f}, mean: {next_token_logits.mean().item():.3f}")
                probs = torch.softmax(next_token_logits, dim=-1)
                top10_probs, top10_indices = torch.topk(probs, k=10, dim=-1)
                print(f"[DEBUG Step {step}] Top 10 tokens: {top10_indices[0].tolist()}")
                print(f"[DEBUG Step {step}] Top 10 probs: {[f'{p:.4f}' for p in top10_probs[0].tolist()]}")

            probs = torch.softmax(next_token_logits, dim=-1)
            

            k = min(50, probs.size(-1)) 
            top_probs, top_indices = torch.topk(probs, k=k, dim=-1)
            
            top_probs = top_probs / top_probs.sum(dim=-1, keepdim=True)
            
            sampled_idx = torch.multinomial(top_probs, num_samples=1)[0, 0].item()
            chosen_token = top_indices[0, sampled_idx].item()
            
            if chosen_token == bos_id:
                if sampled_idx + 1 < len(top_indices[0]):
                    chosen_token = top_indices[0, sampled_idx + 1].item()
            
            if chosen_token == eos_id and len(generated_tokens) == 0:
                if sampled_idx + 1 < len(top_indices[0]):
                    chosen_token = top_indices[0, sampled_idx + 1].item()

            if step < 5:
                print(f"[DEBUG Step {step}] Chosen token: {chosen_token}")

            next_token_tensor = torch.tensor([[chosen_token]], dtype=torch.long, device=device)
            input_ids = torch.cat([input_ids, next_token_tensor], dim=1)

            if chosen_token == eos_id:
                print(f"[DEBUG] EOS reached at step {step}")
                break

            generated_tokens.append(chosen_token)

        print(f"[DEBUG] Total tokens generated: {len(generated_tokens)}")
        return input_ids.squeeze(0).cpu().numpy()


def generate_full_sentence(gloss_sentence: str):
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found in .env file")

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant that converts sign language glosses into fluent, grammatically correct English sentences."),
        ("human", "Please convert the following gloss sentence into a full, natural-sounding sentence dont give anything else just the sentece only nothing else: '{gloss}'")
    ])
    
    llm = ChatGroq(model="llama-3.1-8b-instant", api_key=api_key)
    output_parser = StrOutputParser()
    
    chain = prompt | llm | output_parser
    print(f'My sentence is{gloss_sentence}')
    return chain.invoke({"gloss": gloss_sentence})


def get_translation_from_video(video_path: Path):
    """
    Main function to orchestrate the translation of a sign language video to a full sentence.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint_path = 'weights/caption_model.pth'
    vocab_path = 'data/vocab.txt'
    vocab_size = 11922
    pad_id = 0
    enc_feat_dim = 285
    bos_id = 1
    eos_id = 2

    print("Extracting keypoints from video...")
    keypoints = extract_keypoints_from_video(video_path)
    if keypoints is None:
        return "Error: Could not extract keypoints from the video."
    print(f"Extracted {keypoints.shape[0]} frames of keypoints.")

    print("Loading model and vocabulary...")
    model = caption_model(vocab_size=vocab_size, pad_id=pad_id, enc_feat_dim=enc_feat_dim)
    model.to(device)
    
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
    except FileNotFoundError:
        return f"Error: Model checkpoint not found at {checkpoint_path}"
    except Exception as e:
        return f"Error loading model: {e}"

    idx2word = {}
    try:
        with open(vocab_path, 'r', encoding='utf-8') as f:
            for idx, line in enumerate(f):
                word = line.strip()
                idx2word[idx] = word
    except FileNotFoundError:
        return f"Error: Vocabulary file not found at {vocab_path}"

    print("Translating keypoints to gloss...")
    gloss_ids = greedy_decode(model, keypoints, device, bos_id=bos_id, eos_id=eos_id, temperature=0.8)
    
    gloss_words = [idx2word.get(token_id, "<unk>") for token_id in gloss_ids if token_id not in [bos_id, eos_id]]
    gloss_sentence = " ".join(gloss_words)
    print(f"Generated Gloss: {gloss_sentence}")

    print("\nGenerating full sentence with Groq...")
    try:
        full_sentence = generate_full_sentence(gloss_sentence)
        return full_sentence
    except ValueError as e:
        return f"Error: {e}"
    except Exception as e:
        return f"An error occurred while communicating with the Groq API: {e}"
