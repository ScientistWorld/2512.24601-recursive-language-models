# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-04-12 10:30] - none
- Previous builds: container.def built successfully but setup.sh timed out (20 min limit)
- Root cause: vLLM is a large package (~1GB) taking too long to install in overlay
- Solution: Removed vLLM dependency. Using HuggingFace transformers pipeline directly instead of vLLM server
- Complete rewrite of `method/run_rlm.py`: now uses `AutoModelForCausalLM` + `AutoTokenizer` directly
- Simplified `setup.sh`: only torch, transformers, utilities (no vLLM, no anthropic)
- Removed server startup code from run.sh (no server needed)
- Submitting with test=true to validate pipeline first

## Stop Justification
- Completed at milestone `none`.
