# Overview

- **Paper ID:** 2512.24601
- **Title:** Recursive Language Models
- **Domain:** Large Language Models / Long-Context Processing
- **TL;DR:** RLMs treat long prompts as external environment variables and enable LLMs to recursively call themselves on programatically constructed slices, achieving strong performance on 10M+ token inputs.

## Short Summary

This paper introduces Recursive Language Models (RLMs), an inference-time paradigm that offloads arbitrarily long prompts into a Python REPL environment as a variable, allowing the LLM to write code for examining, decomposing, and recursively querying itself on slices of the input. Unlike approaches that put the full prompt in the LLM context (causing context rot) or use lossy compression, RLMs maintain dense access to the entire context. The authors demonstrate RLMs on GPT-5 and Qwen3-Coder-480B across four long-context benchmarks (S-NIAH, BrowseComp-Plus, OOLONG, OOLONG-Pairs), showing substantial gains over base models and common baselines at comparable cost. They also fine-tune Qwen3-8B on 1,000 RLM trajectories for a 28.3% average improvement.

## Key Results

- RLM(GPT-5) achieves 62% on CodeQA, 91.3% on BrowseComp+ (1K docs), 56.5% on OOLONG, and 58% on OOLONG-Pairs, substantially outperforming base GPT-5 and other agent scaffolds
- Base frontier models degrade severely on long-context tasks while RLMs maintain strong performance from 8K to 10M+ tokens
- RLMs are 2-3x cheaper than summarization agents while outperforming them across all tasks
- Fine-tuned RLM-Qwen3-8B (1,000 training samples) outperforms base Qwen3-8B by 28.3% on average
