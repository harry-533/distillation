def get_char_count(trace):
    return len(trace)

def get_word_count(trace):
    return len(trace.split())

def get_word_length(trace):
    return get_word_count(trace) / get_char_count(trace.replace(" ", "")) if get_char_count(trace) > 0 else 0

def get_sentence_count(trace):
    trace = trace.replace("!", ".").replace("?", ".")
    return len(trace.split(".")) - 1

def get_unique_word_ratio(trace):
    words = trace.split()
    unique_words = set(words)
    return len(unique_words) / len(words) if len(words) > 0 else 0

def get_numerical_count(trace):
    return sum(char.isdigit() for char in trace)

def get_numerical_ratio(trace):
    return get_numerical_count(trace) / get_char_count(trace) if get_char_count(trace) > 0 else 0

def get_bracketed_count(trace):
    count = sum(char in '()[]{}' for char in trace) / 2
    return count

def get_punctuation_count(trace):
    count = sum(char in '.,;:!?' for char in trace) + get_bracketed_count(trace)
    return count

def get_token_length(trace):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    tokens = tokenizer.encode(trace)
    return len(tokens)

def get_repetition_ratio(trace, n=3):
    from collections import Counter
    import re

    words = re.findall(r"\b[\w']+\b", trace.lower())

    ngrams = [tuple(words[i:i+n]) for i in range(len(words) - n + 1)]

    if not ngrams:
        return 0.0

    counts = Counter(ngrams)

    repeated = sum(count for count in counts.values() if count > 1)

    return repeated / len(ngrams)