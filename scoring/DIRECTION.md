# Research Direction

## Research Problem
How can a language model answer questions over inputs far longer than its context window without losing
quality? As prompts grow, single-call quality degrades steeply ("context rot"), and lossy compression
discards details that later turn out to matter. The paper's question: is there a task-agnostic inference
scaffold that keeps dense, fine-grained access to arbitrarily long inputs?

## Core Contribution
Recursive Language Models (RLMs): the prompt is not fed to the model; it is placed in an external
programming environment that the model controls with code, and the model can recursively call a language
model on pieces of the input it constructs programmatically.

## Approach Scope
Improve the RLM scaffold under the fixed model and window. In bounds:
- Better prompting of the root model (instructions, examples) so it writes correct programs over the input
- Better sub-call design: what pieces to send, how to ask, how to parse and aggregate the replies
- Chunking, batching, filtering and caching strategies; fewer or cheaper LM calls for the same quality
- Deciding when to use sub-calls and when plain code suffices
- Error recovery in the root loop (failed code, malformed replies, premature answers)

## Out of Bounds
- Replacing the scaffold with a fundamentally different paradigm (pure retrieval, summarization-only,
  hand-written keyword classifiers that never use the model for meaning).
- Any model other than the served Qwen3-1.7B, or bypassing the LM service and its usage ledger.
- Fine-tuning the served model (the service is fixed; the paper's fine-tuning result is not part of this gym).
- Stored answers, lookup tables of test content, or reading `eval/test/`.
- Modifying `eval/` or the metrics.
