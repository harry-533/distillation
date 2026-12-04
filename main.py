from src.generate_traces import generate_traces
from src.rewrite_traces import rewriteTrace

generated_traces = generate_traces(2)

outputs = {}

for trace in generated_traces:
    print(f"Original Trace: {trace}")
    # check if the paper passes the answer or retains orginal
    rewritten_trace = rewriteTrace(trace[0])
    print(f"Rewritten Trace: {rewritten_trace}\n")

