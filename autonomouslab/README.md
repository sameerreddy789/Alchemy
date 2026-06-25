# AutonomousLab

**Multi-agent R&D pipeline for autonomous GenAI model training.**

AutonomousLab is an agentic system that autonomously plans, provisions, trains, evaluates, and publishes machine learning models — with human oversight at critical gates.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      ORCHESTRATOR                           │
│  Reads goal → delegates to agents → enforces policy gates   │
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

### Key Principles

- **Registry-as-shared-memory**: All agents communicate through a central SQLite registry. No direct agent-to-agent calls.
- **Policies are hard code**: PolicyManager enforces budget/data/publish constraints before any tool execution.
- **Human gates**: Critical decisions (post-mining approval, budget checkpoints, pre-publish) require explicit human approval.
- **Dead-ends tracking**: Failed configurations are recorded to prevent repeated wasted GPU spend.

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env with your API keys
```

### 3. Run the pipeline

```bash
python main.py --goal "Build a Hindi TTS model" --project-type tts --budget 200
```

---

## Module Structure

```
autonomouslab/
├── __init__.py              # Package init
├── main.py                  # CLI entry point (click)
├── orchestrator.py          # Pipeline orchestrator
├── agents/                  # Agent implementations
│   ├── base_agent.py        # BaseAgent abstract class
│   ├── planner.py           # PlannerAgent
│   ├── knowledge_miner.py   # KnowledgeMinerAgent
│   ├── infra_agent.py       # InfraAgent
│   ├── experiment_runner.py # ExperimentRunnerAgent
│   ├── evaluation_agent.py  # EvaluationAgent
│   └── publishing_agent.py  # PublishingAgent
├── state/                   # Shared state layer
│   ├── registry.py          # SQLAlchemy models + ExperimentRegistry
│   └── dead_ends.py         # DeadEndsRegistry
├── tools/                   # External API wrappers
│   ├── llm_tool.py          # LiteLLM wrapper
│   ├── runpod_tool.py       # RunPod GPU management
│   ├── hf_tool.py           # HuggingFace Hub
│   ├── ssh_tool.py          # SSH/SCP for pods
│   ├── notify_tool.py       # Slack/Telegram notifications
│   ├── arxiv_tool.py        # ArXiv paper search
│   ├── wandb_tool.py        # W&B experiment tracking
│   └── pod_watchdog.py      # Pod lifecycle watchdog
├── policies/                # Policy YAML configs + manager
│   └── policy_manager.py    # Policy enforcement engine
├── templates/               # Jinja2 templates
├── domains/                 # Domain profile YAMLs
├── tests/                   # Test suite
└── alembic/                 # Database migrations
```

---

## Policies

All constraints are defined in `policies/*.yaml`:

| Policy | Controls |
|--------|----------|
| `budget_policy.yaml` | GPU hours, dollar spend, instance types |
| `data_policy.yaml` | Approved datasets, license checks, audio quality |
| `publish_policy.yaml` | Quality thresholds, required artifacts, human approval |
| `llm_policy.yaml` | Model selection, fallback chains, cost caps |
| `gate_policy.yaml` | Human approval gates, timeouts, escalation |
| `exploration_policy.yaml` | Convergence detection, concurrent experiments |
| `concurrency_policy.yaml` | Multi-campaign resource allocation |

---

## License

MIT
