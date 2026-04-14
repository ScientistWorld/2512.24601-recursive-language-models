# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-04-14] - none
- Previous session (attempts 1-9): All container build attempts failed
  - 7x /tmp tmpfs (64MB) filled during pip install of PyTorch (~2GB)
  - 1x CUDA base image OOS on build node
  - 1x workspace not accessible in build context (preinstalled copy attempt)
  - Root cause: pip downloads during SIF build go to overlay tmpfs, not host disk
- Key insight from swarm wrapper: setup.sh is intercepted and pip/uv calls get 10min timeout + 3 retries
- New strategy: minimal container.def (no pip), put all pip in setup.sh where swarm wrapper handles timeouts
- Code ready: run_rlm.py (RLM + baseline), generate.py (datasets), eval/metrics.py

### [2026-04-14] - Attempt 10
- container.def: python:3.12-slim-bookworm, no pip, no downloads
- setup.sh: uv pip install --target /opt/pkgs
- Result: FAILED — setup timed out after 1200s. PyTorch (~2GB) download too slow for 20-min setup timeout.

### [2026-04-14] - Attempt 11
- container.def: python:3.12-slim-bookworm, no pip, no downloads (unchanged)
- setup.sh: Copy preinstalled packages from /home/user/environment/preinstalled/ via cp -rT (no network, no pip)
- Result: FAILED — workspace not accessible during build/overlay phase. cp couldn't stat the path.
- Root cause: setup.sh runs inside the overlay build environment where workspace isn't bind-mounted.

### [2026-04-14] - Attempt 12
- container.def: Add %files directive to copy preinstalled packages INTO the SIF during build
- `%files`: /home/user/environment/preinstalled /opt/pkgs (copies from host workspace to container image)
- setup.sh: Just verification (packages already in SIF)
- Key insight: %files runs from host context where /home/user is the actual workspace directory