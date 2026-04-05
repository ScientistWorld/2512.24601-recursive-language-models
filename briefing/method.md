# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

Recursive Language Models (RLMs): an inference-time scaffold that treats the user prompt as part of an external REPL programming environment, enabling the LLM to programmatically examine, decompose, and recursively call itself over slices of the input.

## Approach

**Core insight**: Instead of feeding long prompts directly into the LLM context window, offload the prompt as a variable in a persistent REPL environment. The LLM writes Python code to interact with this variable and can invoke sub-LM calls on programmatically constructed slices.

**Algorithm**:
1. Initialize a Python REPL environment with `context` = user prompt, plus an `llm_query()` function for recursive sub-calls
2. Iteratively call the LLM with only metadata about the context (length, chunk sizes)
3. LLM responds by writing Python code wrapped in triple-backtick `repl` blocks
4. Execute code in REPL, capture stdout/variables, append truncated metadata to LLM history
5. Repeat until LLM returns `FINAL(answer)` or `FINAL_VAR(variable_name)`
6. Return the answer

**Key design choices**:
- Prompt is NOT in the root LLM context — it's a variable in the environment
- Symbolic recursion: sub-LM calls are programmatic (in loops, conditionals), not verbalized
- Unbounded outputs: final answer can come from a REPL variable of arbitrary size
- Code execution enables filtering, chunking, and transformation without LLM context

## Main Claims

**Primary**: RLMs can scale to 10M+ token inputs and substantially outperform base LLMs and common long-context scaffolds on diverse tasks while maintaining comparable cost.

**Secondary**:
- The REPL environment (offloading context as variable) is necessary for handling long inputs
- Recursive sub-calling provides strong benefits on information-dense tasks (OOLONG, OOLONG-Pairs)
- RLM performance degrades much more slowly than base LLM as input length increases
- Inference cost remains comparable to base LLM calls
- Fine-tuning a small model (8B) on RLM trajectories yields rapid improvement (28.3% average gain)
