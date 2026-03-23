"""Application-wide constants."""

# Failure cluster types
FAILURE_RETRIEVAL = "retrieval_failure"
FAILURE_RANKING = "ranking_issue"
FAILURE_CHUNKING = "chunking_issue"
FAILURE_HALLUCINATION = "hallucination"

# Query types in dataset
QUERY_SIMPLE = "simple"
QUERY_MULTI_HOP = "multi_hop"
QUERY_ADVERSARIAL = "adversarial"

# Eval run statuses
STATUS_PENDING = "pending"
STATUS_RUNNING = "running"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"

# Optimization priority
PRIORITY_HIGH = "high"
PRIORITY_MEDIUM = "medium"
PRIORITY_LOW = "low"

# Metric thresholds for failure detection
PRECISION_FAILURE_THRESHOLD = 0.40
FAITHFULNESS_FAILURE_THRESHOLD = 0.50
FAITHFULNESS_RANKING_THRESHOLD = 0.50
FAITHFULNESS_HALLUCINATION_THRESHOLD = 0.40
RELEVANCE_HALLUCINATION_THRESHOLD = 0.70
FAITHFULNESS_STD_THRESHOLD = 0.30
