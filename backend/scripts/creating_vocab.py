import pandas as pd
from pathlib import Path
from logs.caption_log import caption_logger

SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]
OUTPUT = Path("data/vocab.txt")
logger = caption_logger().get_logger()

def main():
    csv_path = 'data/processed/labels/train.csv'
    p = Path(csv_path)
    if not p.is_file():
        logger.error(f"File not found: {p}")
        return

    try:
        df = pd.read_csv(p)
    except pd.errors.ParserError as e:
        logger.error(f"Error reading CSV: {e}")
        return
    except Exception as e:
        logger.error(f"An unexpected error occurred while reading the CSV: {e}")
        return

    if 'SENTENCE' not in df.columns:
        logger.error("CSV must have a 'SENTENCE' column.")
        return

    sentences = df['SENTENCE'].dropna().astype(str)

    seen = set()
    tokens_in_order = []
    for sent in sentences:
        for tok in sent.strip().split():
            if tok not in SPECIALS and tok not in seen:
                seen.add(tok)
                tokens_in_order.append(tok)

    vocab = SPECIALS + tokens_in_order

    try:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text("\n".join(vocab) + "\n", encoding="utf-8")
        logger.info(f"Saved {len(vocab)} tokens to {OUTPUT}")
    except Exception as e:
        logger.error(f"Error writing vocabulary file: {e}")

if __name__ == "__main__":
    main()
