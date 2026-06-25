# ⚗️ Alchemy

**Autonomous multi-agent R&D pipeline for GenAI model fine-tuning.**

> [!NOTE]
> **Alchemy** is an autonomous multi-agent framework that automates the entire GenAI fine-tuning lifecycle from a single plain-text goal. 
> By coordinating specialized agents through a shared-state registry, it orchestrates recipe mining, cloud GPU provisioning, training, evaluation, and model publishing under strict budget safety policies.

---

## 🏗️ Architecture

Alchemy uses a **registry-as-shared-memory** pattern, ensuring all communication between agents flows through a central SQLAlchemy database (`state/registry.db`). No agent directly invokes another.

```
                  ┌─────────────────────────────────────────────────────────────┐
                  │                        ORCHESTRATOR                         │
                  │   Reads goal → delegates to agents → enforces policy gates  │
                  └────┬──────┬──────┬──────┬──────┬──────┬─────────────────────┘
                       │      │      │      │      │      │
                       ▼      ▼      ▼      ▼      ▼      ▼
                    Planner  KMiner  Infra  ExpRun  Eval  Publish
                       │      │      │      │      │      │
                       └──────┴──────┴──────┴──────┴──────┘
                                         │
                                 ┌───────▼───────┐
                                 │   REGISTRY    │   ← SQLite shared memory
                                 │  (state/*.db) │
                                 └───────┬───────┘
                                         │
                                 ┌───────▼───────┐
                                 │   POLICIES    │   ← YAML hard constraints
                                 │  (policies/*) │   (budget, data, publish)
                                 └───────────────┘
```

### 🗝️ Core Principles

- **Shared State Memory**: State is globally visible and persisted in the `ExperimentRegistry`. If a stage crashes, the pipeline resumes exactly where it left off.
- **Hard-Coded Policy Manager**: The `PolicyManager` loads declarative YAML constraints that govern LLM spend, data licensing, GPU hour limits, and publication thresholds.
- **Human-in-the-Loop Gates**: Multi-stage gates (`POST_MINING` for recipe selection and `PRE_PUBLISH` for deployment) allow humans to review syntheses before committing budget or publishing models.
- **Failures-as-Data**: Stems from Karpathy's auto-research baseline. Unstable training runs and poor hyperparameters are hashed and logged to `dead_ends.json` to prevent the search space from visiting failed configurations again.

---

## ⚡ Quick Start

### 1. Installation
Install project dependencies:
```bash
pip install -r autonomouslab/requirements.txt
```

### 2. Configure Environment
Create and edit your environment variables:
```bash
cp autonomouslab/.env.example autonomouslab/.env
```
Add your credentials (`RUNPOD_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `HF_TOKEN`, etc.) to the `.env` file.

### 3. Run a Dry-Run Campaign
To run the entire pipeline end-to-end in **mock plan-only** mode (skips real RunPod GPU provisioning and API charges):
```bash
python -m autonomouslab.main run --goal "Fine-tune IndexTTS2 on Hindi" --project-type tts --budget 20 --dry-run
```

### 4. Run Live Campaign
To run a live R&D campaign with real cloud resource creation:
```bash
python -m autonomouslab.main run --goal "Fine-tune IndexTTS2 on Hindi" --project-type tts --budget 200
```

---

## 📂 Project Structure

```
autonomouslab/
├── main.py                  # CLI entry point (click)
├── orchestrator.py          # Sequential 8-stage pipeline runner
├── agents/                  # Agent implementations
│   ├── base_agent.py        # Abstract base class enforcing idempotency
│   ├── planner.py           # Stage 1: Generates research specifications
│   ├── knowledge_miner.py   # Stage 2: Mines arXiv, HF, and GitHub for configs
│   ├── infra_agent.py       # Stage 4: Provisions RunPod GPU instances
│   ├── experiment_runner.py # Stage 5: SSHs into pod and manages training logs
│   ├── evaluation_agent.py  # Stage 7: Runs WER/MOS evaluations inside pod
│   └── publishing_agent.py  # Stage 8: Packages models and pushes to HF Hub
├── state/                   # Registry models and state access
│   ├── registry.py          # SQLAlchemy SQLite DB management
│   └── dead_ends.py         # O(1) hashed dead end hyperparameter filter
├── tools/                   # Isolated API wrappers
│   ├── llm_tool.py          # LiteLLM completion router with fallback chains
│   ├── runpod_tool.py       # RunPod GPU provisioning
│   ├── hf_tool.py           # HF Hub repository uploads
│   ├── ssh_tool.py          # Remote host file transfer and command execution
│   ├── notify_tool.py       # Slack, CLI, and Telegram alert delivery
│   ├── arxiv_tool.py        # Academic paper search
│   ├── wandb_tool.py        # Weights & Biases telemetry log sync
│   └── pod_watchdog.py      # Background cron script to kill expired GPU pods
├── policies/                # Declarative constraints
│   ├── policy_manager.py    # Policy verification engine
│   └── *.yaml               # YAML configuration specs
├── templates/               # Jinja2 demo and model card configs
├── domains/                 # Domain profile definitions
├── tests/                   # Full pytest suite
└── alembic.ini              # DB migration configuration
```

---

## 🧪 Testing

Alchemy is fully tested. Run the test suite:
```bash
python -m pytest autonomouslab/tests -v
```
All 11 suite tests check agent state CRUD, budget capping policies, license validators, and mock LLM synthesis.

---

## 🛡️ License

This project is licensed under the [MIT License](LICENSE).
