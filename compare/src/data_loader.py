import pandas as pd
from pythainlp import word_tokenize as thai_tokenize
from pyidaungsu import tokenize as my_tokenize

def preprocess_text(text, lang='th'):
    if lang == 'th':
        return " ".join(thai_tokenize(text))
    elif lang == 'my':
        return " ".join(my_tokenize(text))
    return text

def load_parallel_dataset(path):
    df = pd.read_csv(path)
    # Applying segmentation for better BLEU scores
    df['th_seg'] = df['thai'].apply(lambda x: preprocess_text(x, 'th'))
    df['my_seg'] = df['myanmar'].apply(lambda x: preprocess_text(x, 'my'))
    return df