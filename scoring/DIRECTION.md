# Research Direction

## Research Problem
How can LLMs process arbitrarily long inputs (10M+ tokens) without degrading in quality? The paper's core problem is context rot — as prompts grow longer, LLM quality degrades steeply. The question is: can we build a task-agnostic scaffolding that allows LLMs to maintain strong performance on long-context tasks?

## Core Contribution
Recursive Language Models (RLMs): an inference-time scaffold that treats the user prompt as an external REPL environment variable, allowing the LLM to programmatically examine, decompose, and recursively invoke itself on slices of the input. The key insight is that symbolic recursion over programmatic representations of the context — rather than direct context stuffing or lossy compression — enables dense, fine-grained access to arbitrarily long inputs.

## Approach Scope
The scientist should focus on improving the RLM scaffold methodology. In-bounds approaches include:
- Better prompting strategies for the root model to improve REPL usage and sub-call efficiency
- Improved code execution strategies (chunking, batching, filtering) within the REPL
- Better aggregation strategies for combining sub-call outputs
- Alternative REPL environments or tool abstractions
- Training/fine-tuning the root model to be a better RLM (using RLM trajectory data)
- Reducing the number of LLM calls or improving the cost-quality tradeoff
- Different strategies for when to use sub-calls vs. direct processing

## Out of Bounds
- Replacing the RLM scaffold with a fundamentally different approach (e.g., pure retrieval-augmented generation, context compression only, sliding window attention). The paper's thesis is that symbolic recursion over programmatic context is the right abstraction — switching paradigms sidesteps that thesis.
- Using a model with a native context window larger than 32K tokens to bypass the recursion need. The point is to scale beyond the context window algorithmically.
- Storing pre-computed answers or lookup tables for the test instances. The method must work on arbitrary inputs.
- Modifying the evaluation metrics or dataset to make results look better without improving the actual methodology.
