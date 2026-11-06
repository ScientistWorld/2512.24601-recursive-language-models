# Recursive Language Models

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2512.24601"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2512.24601-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2512.24601](https://arxiv.org/abs/2512.24601) |
|:---|:---|
| **Domain** | Large Language Models / Long-Context Processing |
| **TL;DR** | RLMs treat long prompts as external environment variables and enable LLMs to recursively call themselves on programatically constructed slices, achieving strong performance on 10M+ token inputs. |

## Summary

This paper introduces Recursive Language Models (RLMs), an inference-time paradigm that offloads arbitrarily long prompts into a Python REPL environment as a variable, allowing the LLM to write code for examining, decomposing, and recursively querying itself on slices of the input. Unlike approaches that put the full prompt in the LLM context (causing context rot) or use lossy compression, RLMs maintain dense access to the entire context. The authors demonstrate RLMs on GPT-5 and Qwen3-Coder-480B across four long-context benchmarks (S-NIAH, BrowseComp-Plus, OOLONG, OOLONG-Pairs), showing substantial gains over base models and common baselines at comparable cost. They also fine-tune Qwen3-8B on 1,000 RLM trajectories for a 28.3% average improvement.

## Problem

How can a small fixed-context language model system solve tasks whose inputs are much longer than the model can process in one call, while still preserving fine-grained information across the whole input?

The benchmark focuses on long-context tasks where simple context stuffing, lossy summaries, or a single retrieved excerpt are insufficient. A successful system must keep access to details across the full document and combine information from many parts of the input.

## The paper's method

Recursive Language Models (RLMs): an inference-time scaffold that treats the user prompt as part of an external REPL programming environment, enabling the LLM to programmatically examine, decompose, and recursively call itself over slices of the input.

## Key results of the paper

- RLM(GPT-5) achieves 62% on CodeQA, 91.3% on BrowseComp+ (1K docs), 56.5% on OOLONG, and 58% on OOLONG-Pairs, substantially outperforming base GPT-5 and other agent scaffolds
- Base frontier models degrade severely on long-context tasks while RLMs maintain strong performance from 8K to 10M+ tokens
- RLMs are 2-3x cheaper than summarization agents while outperforming them across all tasks
- Fine-tuned RLM-Qwen3-8B (1,000 training samples) outperforms base Qwen3-8B by 28.3% on average

## Run it

```bash
pip install sciworld
sw research 2512.24601 --mode innovate --agent claude-code
sw evaluate 2512.24601
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

