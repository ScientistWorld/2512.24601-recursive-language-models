# Problem Definition

## Research Question

How can a small fixed-context language model system solve tasks whose inputs are much longer than the model can process in one call, while still preserving fine-grained information across the whole input?

The benchmark focuses on long-context tasks where simple context stuffing, lossy summaries, or a single retrieved excerpt are insufficient. A successful system must keep access to details across the full document and combine information from many parts of the input.

## Why It Matters

Language model systems are increasingly expected to work over long documents, code repositories, conversation histories, and agent traces. Standard single-call prompting degrades as inputs approach or exceed the context window, while compression can discard facts needed later. A reusable long-context benchmark should therefore test whether a system can maintain accuracy under growing input length and increasing aggregation complexity.

## Task Families

- **Single fact retrieval**: recover a hidden fact from a large collection of irrelevant text.
- **Linear aggregation**: infer a semantic property of every entry spread across a long document and aggregate it (how many entries have a property, which property is most or least common, how two properties compare).
- **Pairwise aggregation**: identify pairs of entries that jointly satisfy a property, requiring comparisons across many entry pairs.

## Success Criteria

A successful solution should:

- Handle inputs beyond the model's native context window.
- Preserve specific facts instead of relying only on coarse summaries.
- Aggregate information across the full input.
- Improve substantially over a direct single-call baseline.
- Stay within the fixed small model, its context window and a usage budget; language-model usage is reported with every score.
