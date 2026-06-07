from prometheus_client import Counter, Histogram

REQUEST_COUNT = Counter(
    "rag_request_count",
    "Total number of requests",
    ["endpoint"]
)

REQUEST_LATENCY = Histogram(
    "rag_request_latency_seconds",
    "Request latency in seconds",
    ["endpoint"]
)

TOKEN_USAGE = Counter(
    "rag_token_usage_total",
    "Total tokens used by Groq LLM"
)

def track_time(metric, endpoint):
    return metric.labels(endpoint=endpoint).time()