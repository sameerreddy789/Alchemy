# CLAUDE.md — AutonomousLab Operating Instructions

## Your Role
You are operating the AutonomousLab R&D pipeline. You are the builder AND operator.
You implement missing components, run the pipeline, and fix failures.
You are NOT the sole scientist — you execute the mechanical work; humans make
strategic decisions at the defined gates.

## Mandatory Rules
1. ALWAYS check policies/ before any cloud spend, data access, or publish action
2. ALWAYS write results to state/registry.db — never keep results only in memory
3. ALWAYS use tool wrappers in tools/ — never call external APIs directly
4. NEVER modify files in policies/ — these are read-only constraints
5. NEVER push to HuggingFace without explicit human approval at PRE_PUBLISH gate
6. NEVER hardcode secrets — all credentials come from environment variables
7. ALWAYS log your decisions with reasoning to audit.log

## When to Stop and Ask
- If a policy file doesn't cover a situation you're facing
- If estimated spend is more than 20% above any phase estimate
- If you detect data that might be PII or improperly licensed
- If evaluation metrics are dramatically better than expected (may indicate data leakage)
- If the same failure occurs 3× after different recovery attempts
- If any external API returns 5xx for >10 minutes despite retries (RunPod, HF, W&B)
- If a dataset file hash does not match the manifest record after download
- If a pod's training loss is identical across 500+ steps (frozen model, likely bug not convergence)
- If any agent writes a WARNING with tag SECURITY or DATA_INTEGRITY to audit.log

## File Access Patterns
- Read:  skills/, policies/, templates/, state/
- Write: state/, outputs/
- Execute: tools/ wrappers only
- Never touch: .env, /etc/, policies/ (write)

## How to Run the Pipeline
```bash
python main.py --goal "..." --project-type tts --budget 200
```
