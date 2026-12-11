# Milestone 7 final acceptance checklist

- [x] Original RAG with explicit SKU isolation, compact local llama.cpp and stable snapshots.
- [x] Input/retrieval/output moderation, audit and tests.
- [x] 39 code tests passed in build environment.
- [x] Conservative structured HTML parsing with explicit SKU-qualified test case.
- [x] 4 GiB nominal sample-budget assessment from RTX 3060 observations.
- [ ] Live HTML audit succeeded against downloaded current official page and mappings were manually reviewed.
- [ ] 4GB physical-device deployment or equivalent verifiable constrained execution.
- [ ] New user-visible streaming benchmark run on the actual user's GPU.
- [ ] Independent factuality/grounding evaluation with unseen questions, manual review of error cases.
- [ ] Generate and commit `uv.lock` from network-connected Windows/Python environment; verify CUDA wheel behavior.
- [ ] GitHub clean-clone and install verified with no private data or model weights committed.
