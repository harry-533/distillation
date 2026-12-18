from dataset import get_trace_example
from analyse_trace import analyse_traces

traces = []
for row in range(10):
    trace = get_trace_example(row)
    traces.append(trace)

analyse_traces(traces)