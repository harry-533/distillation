from pathlib import Path
from datasets import Dataset

def get_trace_example(row):
    folder = Path("data/gsm8k/semantic")
    arrow_files = list(folder.glob("*.arrow"))
    
    dataset = Dataset.from_file(str(arrow_files[0])) 

    return (dataset[row]['problem'], dataset[row]['original_trace'], dataset[row]['rewrite_trace'])