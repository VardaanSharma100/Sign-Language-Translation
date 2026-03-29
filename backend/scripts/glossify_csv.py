from __future__ import annotations
import argparse  
import csv       
import re
from pathlib import Path
from typing import List, Tuple, Optional, Set
import pandas as pd 
from logs.caption_log import caption_logger

logger = caption_logger().get_logger()

_SPACY_NLP = None
_NLTK_WN = None

STOPWORDS = {
    "a","an","the","to","of","is","are","am","was","were","be","been","being",
    "do","does","did","have","has","had","will","would","shall","should","can","could","may","might","must",
    "and","or","but","that","this","those","these","for","from","on","at","by","with","as","in","into","over","under",
    "up","down","out","about","off","again","further","then","once","here","there","when","where","why","how",
    "all","any","both","each","few","more","most","other","some","such","only","own","same","so","than","too","very",
    "just","now","if","because","until","while","during","through","throughout","within","without","between","before","after",
    "it","its"
}

NEGATIONS_STRICT = {"not"}
NEGATIONS_BROAD = {"not", "never", "nothing", "nobody", "none", "nowhere", "cannot"}

TIME_PHRASES = {
    "last night": "last_night",
    "this morning": "this_morning",
    "this afternoon": "this_afternoon",
    "this evening": "this_evening",
    "at night": "at_night",
    "in the morning": "in_morning",
    "in the afternoon": "in_afternoon",
    "in the evening": "in_evening",
    "next week": "next_week",
    "last week": "last_week",
    "this week": "this_week",
    "next month": "next_month",
    "last month": "last_month",
    "this month": "this_month",
    "next year": "next_year",
    "last year": "last_year",
    "this year": "this_year",
}

TIME_WORDS = {
    "today","tomorrow","yesterday","tonight","morning","afternoon","evening",
    "later","soon","now","weekend","monday","tuesday","wednesday","thursday","friday","saturday","sunday",
    "jan","feb","mar","apr","may","jun","jul","aug","sep","sept","oct","nov","dec",
} | {v for v in TIME_PHRASES.values()}

PLACE_PHRASES = {
    "police station": "police_station",
    "bus stop": "bus_stop",
    "railway station": "railway_station",
    "train station": "train_station",
    "movie theater": "movie_theater",
}

PLACE_WORDS = {
    "home","school","hospital","office","market","store","shop","park","station","airport","university","college","bank",
    "kitchen","room","bathroom","bedroom","restaurant","cafe","library","gym","theater","cinema","bus","train","metro",
    "temple","church","mosque","court","hotel","museum","class","classroom",
} | {v for v in PLACE_PHRASES.values()}

PRONOUNS = {"i","you","he","she","we","they","me","him","her","us","them","my","your","his","our","their"}
COLORS = {"red","blue","green","yellow","black","white","orange","purple","pink","brown","gray","grey"}

COMMON_VERBS = {
    "be","have","do","go","get","make","know","think","take","see","come","want","use","find","give","tell",
    "work","call","try","ask","need","feel","become","leave","put","mean","keep","let","begin","seem",
    "help","show","hear","play","run","move","live","believe","bring","write","provide","sit","stand","lose",
    "pay","meet","include","continue","set","learn","change","lead","understand","watch","follow","stop","create",
    "speak","read","spend","grow","open","walk","win","offer","remember","love","eat","drink","buy","sell",
    "drive","study","teach","look","say","talk","sign","go","come","take","give"
}

CONTRACTIONS = {
    "can't": "cannot",
    "won't": "will not",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "haven't": "have not",
    "hasn't": "has not",
    "hadn't": "had not",
    "shouldn't": "should not",
    "wouldn't": "would not",
    "couldn't": "could not",
    "mustn't": "must not",
    "i'm": "i am",
    "you're": "you are",
    "he's": "he is",
    "she's": "she is",
    "it's": "it is",
    "we're": "we are",
    "they're": "they are",
    "i've": "i have",
    "you've": "you have",
    "we've": "we have",
    "they've": "they have",
    "i'll": "i will",
    "you'll": "you will",
    "he'll": "he will",
    "she'll": "she will",
    "we'll": "we will",
    "they'll": "they will",
    "there's": "there is",
    "that's": "that is",
    "what's": "what is",
    "who's": "who is",
    "let's": "let us",
}

PUNCT_RE = re.compile(r"[^\w\s_-]")
SPACE_RE = re.compile(r"\s+")
DIGIT_RE = re.compile(r"^\d+([.,]\d+)?$")

def spacy_load():
    global _SPACY_NLP
    if _SPACY_NLP is None:
        try:
            import spacy
            _SPACY_NLP = spacy.load("en_core_web_sm")
        except ImportError:
            logger.error("Spacy not installed. Please install it with: pip install spacy")
            return False
        except OSError:
            logger.error("Spacy 'en_core_web_sm' model not found. Please download it with: python -m spacy download en_core_web_sm")
            return False
    return True

def nltk_load():
    global _NLTK_WN
    if _NLTK_WN is None:
        try:
            import nltk
            from nltk.corpus import wordnet
            nltk.download('wordnet', quiet=True)
            _NLTK_WN = wordnet
        except ImportError:
            logger.error("NLTK not installed. Please install it with: pip install nltk")
            return False
    return True

def expand_contractions(s: str) -> str:
    s_low = s.lower()
    for k, v in CONTRACTIONS.items():
        s_low = re.sub(rf"\b{re.escape(k)}\b", v, s_low)
    return s_low

def mark_multiword_phrases(s_low: str, phrase_map: dict) -> str:
    out = s_low
    for phrase, token in phrase_map.items():
        out = re.sub(rf"\b{re.escape(phrase)}\b", token, out)
    return out

def simple_lemma(word: str) -> str:
    w = word
    if w.endswith("'s"):
        w = w[:-2]
    if len(w) > 4 and w.endswith("ing"):
        base = w[:-3]
        if len(base) > 2 and base[-1] == base[-2]:
            base = base[:-1]
        if base.endswith("y"):
            return base
        return base
    if len(w) > 3 and w.endswith("ed"):
        base = w[:-2]
        if len(base) > 2 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if len(w) > 3 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 2 and w.endswith("es"):
        return w[:-2]
    if len(w) > 2 and w.endswith("s"):
        return w[:-1]
    return w

def lemma_with_backoffs(token: str, use_spacy: bool, spacy_doc=None, use_nltk: bool=False) -> str:
    if use_spacy and spacy_doc is not None:
        for t in spacy_doc:
            if t.text.lower() == token.replace("_", " ").replace("-", " "):
                lem = t.lemma_.lower()
                return lem
        if len(spacy_doc):
            return spacy_doc[0].lemma_.lower()

    if use_nltk:
        wn = nltk_load()
        w = token
        lem = wn.lemmatize(w, pos="v")
        if lem == w:
            lem = wn.lemmatize(w, pos="n")
        if lem == w:
            lem = wn.lemmatize(w, pos="a")
        if lem == w:
            lem = wn.lemmatize(w, pos="r")
        return lem

    return simple_lemma(token)

def reorder_colors_adjacent(tokens: List[str]) -> List[str]:
    out = tokens[:]
    i = 0
    while i < len(out) - 1:
        if out[i].lower() in COLORS and out[i+1].lower() not in COLORS:
            out[i], out[i+1] = out[i+1], out[i]
            i += 2
        else:
            i += 1
    return out

def partition_time_place(tokens: List[str]) -> Tuple[List[str], List[str], List[str]]:
    time, place, rest = [], [], []
    for tok in tokens:
        key = tok.lower().replace("-", "_")
        if key in TIME_WORDS:
            time.append(tok.replace("_", "-"))
        elif key in PLACE_WORDS:
            place.append(tok.replace("_", "-"))
        else:
            rest.append(tok)
    return time, place, rest

def dedup_consecutive(tokens: List[str]) -> List[str]:
    if not tokens:
        return tokens
    out = [tokens[0]]
    for t in tokens[1:]:
        if t != out[-1]:
            out.append(t)
    return out

def sentence_to_gloss(
    s: str,
    keep_pronouns: bool,
    negation_mode: str,
    dedup: bool,
    use_spacy: bool,
    use_nltk: bool
) -> str:
    if not s:
        return ""

    s_low = expand_contractions(s)
    s_low = mark_multiword_phrases(s_low, TIME_PHRASES)
    s_low = mark_multiword_phrases(s_low, PLACE_PHRASES)
    s_low = PUNCT_RE.sub(" ", s_low)
    s_low = SPACE_RE.sub(" ", s_low).strip()

    tokens = s_low.split(" ") if s_low else []

    spacy_doc = None
    if use_spacy and tokens:
        nlp = spacy_load()
        spacy_doc = nlp(s)

    neg_set = NEGATIONS_BROAD if negation_mode == "broad" else NEGATIONS_STRICT

    kept: List[str] = []
    for t in tokens:
        if not t:
            continue
        if DIGIT_RE.match(t):
            kept.append(t.upper())
            continue

        lw = t.lower()

        if lw in neg_set:
            kept.append("NOT")
            continue

        if lw in STOPWORDS:
            continue

        lem = lemma_with_backoffs(lw, use_spacy=use_spacy, spacy_doc=spacy_doc, use_nltk=use_nltk)

        if lem in PRONOUNS and not keep_pronouns:
            continue

        if lem in STOPWORDS:
            continue

        kept.append(lem.upper())

    if not kept:
        return ""

    if use_spacy and spacy_doc is not None and spacy_doc.ents:
        ent_tokens: Set[str] = set()
        for e in spacy_doc.ents:
            txt = re.sub(PUNCT_RE, " ", e.text).strip()
            if txt:
                ent_tokens.add(txt.upper().replace(" ", "-"))
        for ent in sorted(ent_tokens, key=len, reverse=True):
            if ent not in kept:
                kept.append(ent)

    time, place, rest = partition_time_place(kept)
    rest = reorder_colors_adjacent(rest)

    subject: List[str] = []
    objects: List[str] = []
    verbs: List[str] = []
    others: List[str] = []
    nots: List[str] = []

    if use_spacy and spacy_doc is not None:
        sp_lemmas = [t.lemma_.upper() if t.lemma_ != "-PRON-" else t.text.upper() for t in spacy_doc]
        sp_deps = [t.dep_ for t in spacy_doc]
        sp_pos = [t.pos_ for t in spacy_doc]

        subj_set = {sp_lemmas[i] for i in range(len(spacy_doc)) if sp_deps[i] in ("nsubj","nsubjpass","expl","attr")}
        verb_set = {sp_lemmas[i] for i in range(len(spacy_doc)) if sp_pos[i] in ("VERB","AUX")}
        obj_set  = {sp_lemmas[i] for i in range(len(spacy_doc)) if sp_deps[i] in ("dobj","obj","pobj","dative")}

        for tok in rest:
            t_upper = tok
            if t_upper == "NOT":
                nots.append(t_upper)
            elif t_upper in subj_set:
                subject.append(t_upper)
            elif t_upper in obj_set:
                objects.append(t_upper)
            elif t_upper in verb_set:
                verbs.append(t_upper)
            else:
                others.append(t_upper)
    else:
        for tok in rest:
            u = tok
            if u == "NOT":
                nots.append(u)
            elif u.lower() in COMMON_VERBS:
                verbs.append(u)
            elif u.lower() in PRONOUNS:
                subject.append(u)
            else:
                if not subject:
                    subject.append(u)
                else:
                    objects.append(u)

    final = time + subject + objects + nots + verbs + others + place

    if dedup:
        final = dedup_consecutive(final)

    final = [t.replace("_", "-") for t in final]

    return " ".join(final)

def main():
    parser = argparse.ArgumentParser(description="Glossify CSV")
    parser.add_argument("--input", type=str, required=True, help="Input CSV file")
    parser.add_argument("--output", type=str, help="Output CSV file (optional)")
    parser.add_argument("--lemmatize", action="store_true", help="Lemmatize words")
    parser.add_argument("--remove-stopwords", action="store_true", help="Remove stopwords")
    args = parser.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output) if args.output else None

    if not in_path.is_file():
        logger.error(f"Input file not found: {in_path}")
        return

    if not spacy_load() or not nltk_load():
        return

    try:
        df = pd.read_csv(in_path)
    except Exception as e:
        logger.error(f"Error reading input CSV: {e}")
        return

    if 'SENTENCE' not in df.columns:
        logger.error("Input CSV must have a 'SENTENCE' column.")
        return

    df["GLOSS"] = df["SENTENCE"].astype(str).apply(
        lambda s: " ".join(sentence_to_gloss(s, lemmatize=args.lemmatize, remove_stopwords=args.remove_stopwords))
    )

    if out_path:
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(out_path, index=False, quoting=csv.QUOTE_ALL)
            logger.info(f"Saved glossed CSV to {out_path}")
        except Exception as e:
            logger.error(f"Error writing output CSV: {e}")
    else:
        print(df.to_string())

if __name__ == "__main__":
    main()