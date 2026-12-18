from extract_characteristics import *
import pandas as pd

def analyse_trace(trace_details, j):
    trace = trace_details[j]
    characteristics = {
        "problem": trace_details[0],
        "trace": trace,
        "char_count": get_char_count(trace),
        "word_count": get_word_count(trace),
        "word_length": get_word_length(trace),
        "sentence_count": get_sentence_count(trace),
        "unique_word_ratio": get_unique_word_ratio(trace),
        "numerical_count": get_numerical_count(trace),
        "numerical_ratio": get_numerical_ratio(trace),
        "bracketed_count": get_bracketed_count(trace),
        "punctuation_count": get_punctuation_count(trace),
        "token_length": get_token_length(trace),
        "repetition_ratio": get_repetition_ratio(trace),
        "trace_value": 'NaN'
    }
    return characteristics

def analyse_traces(traces):
    results = []

    for i in range(len(traces)):
        for j in range(1, 3):
            characteristics = analyse_trace(traces[i], j)
            results.append(characteristics)
        

    df = pd.DataFrame(results)
    df.to_excel("traces.xlsx", index=False, engine="openpyxl")
    return df