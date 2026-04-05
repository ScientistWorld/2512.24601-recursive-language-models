# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

Large language models (LLMs) have fixed context windows and exhibit quality degradation ("context rot") as prompts grow longer. How can an LLM system process arbitrarily long inputs (10M+ tokens) without copying the full prompt into the LLM's context window?

The core challenge: existing approaches either (a) put the full prompt in context causing degradation, (b) use lossy compression losing fine details, or (c) are limited by the LLM's output length. A solution must enable dense, fine-grained access to arbitrarily long contexts while producing unbounded-length outputs.

## Why It Matters

LLMs are increasingly used for long-horizon tasks processing tens of millions of tokens. Current methods break down for inputs beyond the context window or suffer severe quality degradation. A solution would enable LLMs to handle arbitrary-length documents, code repositories, conversation histories, and agent trajectories — a fundamental capability for real-world deployment.

## Success Criteria

A successful solution should:
- Process inputs far beyond the LLM's native context window (10M+ tokens)
- Maintain strong quality even as input length grows
- Enable dense access to the full context (not just summarized/compressed excerpts)
- Handle tasks requiring semantic aggregation over entire documents
- Produce outputs longer than the LLM's native output limit
- Scale to quadratic-complexity tasks (processing all pairs of N items)
