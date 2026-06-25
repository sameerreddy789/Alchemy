"""SQLAlchemy database models and ExperimentRegistry for campaign state tracking."""

from __future__ import annotations

import datetime
from contextlib import contextmanager
from typing import Any, Generator
from sqlalchemy import (
    create_engine,
    Column,
    String,
    Float,
    Integer,
    Boolean,
    DateTime,
    ForeignKey,
    JSON,
    UniqueConstraint,
)
from sqlalchemy.orm import declarative_base, sessionmaker, relationship

Base = declarative_base()

class Campaign(Base):
    __tablename__ = "campaigns"

    id = Column(String, primary_key=True)
    goal = Column(String, nullable=False)
    project_type = Column(String, default="tts")
    status = Column(String, default="planning")  # planning|mining|provisioning|training|evaluating|publishing|completed|failed|stopped
    budget_cap = Column(Float, nullable=False)
    gpu_hours_cap = Column(Float, nullable=False)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.datetime.utcnow, onupdate=datetime.datetime.utcnow)

    runs = relationship("Run", back_populates="campaign", cascade="all, delete-orphan")
    artifacts = relationship("Artifact", back_populates="campaign", cascade="all, delete-orphan")

class Run(Base):
    __tablename__ = "runs"

    id = Column(String, primary_key=True)
    campaign_id = Column(String, ForeignKey("campaigns.id"), nullable=False)
    track_id = Column(String, default="")
    team = Column(String, nullable=True)
    status = Column(String, default="queued")  # queued|running|completed|failed|killed|timeout
    config = Column(JSON, nullable=False)
    metrics = Column(JSON, default=dict)
    gpu_hours = Column(Float, default=0.0)
    checkpoint_path = Column(String, nullable=True)
    error_message = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.datetime.utcnow, onupdate=datetime.datetime.utcnow)

    campaign = relationship("Campaign", back_populates="runs")
    checkpoints = relationship("Checkpoint", back_populates="run", cascade="all, delete-orphan")

class StageStatus(Base):
    __tablename__ = "stage_statuses"

    id = Column(Integer, primary_key=True, autoincrement=True)
    campaign_id = Column(String, nullable=False)
    stage_name = Column(String, nullable=False)
    status = Column(String, default="not_started")  # not_started|in_progress|completed|failed
    started_at = Column(DateTime, default=datetime.datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)
    cached_result_path = Column(String, nullable=True)
    progress_checkpoint = Column(JSON, nullable=True)
    error_message = Column(String, nullable=True)

    __table_args__ = (
        UniqueConstraint("campaign_id", "stage_name", name="uq_campaign_stage"),
    )

class Pod(Base):
    __tablename__ = "pods"

    id = Column(String, primary_key=True)
    campaign_id = Column(String, nullable=False)
    track_id = Column(String, default="")
    gpu_type = Column(String, nullable=False)
    status = Column(String, default="running")  # starting|running|stopped|failed|terminated_by_watchdog
    expected_termination = Column(DateTime, nullable=False)
    cost_per_hour = Column(Float, default=0.0)
    connection_info = Column(JSON, default=dict)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

class Checkpoint(Base):
    __tablename__ = "checkpoints"

    id = Column(String, primary_key=True)
    run_id = Column(String, ForeignKey("runs.id"), nullable=False)
    campaign_id = Column(String, nullable=False)
    step = Column(Integer, nullable=False)
    storage_path = Column(String, nullable=False)
    model_hash = Column(String, nullable=True)
    config_hash = Column(String, nullable=True)
    dataset_manifest_hash = Column(String, nullable=True)
    metrics = Column(JSON, default=dict)
    is_champion = Column(Boolean, default=False)
    is_published = Column(Boolean, default=False)
    status = Column(String, default="retained")  # retained|pruned|rolled_back|quarantined
    data_contamination_check = Column(String, default="pending")  # passed|failed|pending
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    run = relationship("Run", back_populates="checkpoints")

class Artifact(Base):
    __tablename__ = "artifacts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    campaign_id = Column(String, ForeignKey("campaigns.id"), nullable=False)
    artifact_type = Column(String, nullable=False)
    data = Column(JSON, nullable=False)
    path = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    campaign = relationship("Campaign", back_populates="artifacts")

class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    agent = Column(String, nullable=False)
    action = Column(String, nullable=False)
    details = Column(JSON, default=dict)
    campaign_id = Column(String, nullable=True)


class ExperimentRegistry:
    def __init__(self, db_url: str = "sqlite:///state/registry.db"):
        import os
        # Ensure directory exists for sqlite
        if db_url.startswith("sqlite:///"):
            db_path = db_url.replace("sqlite:///", "")
            db_dir = os.path.dirname(db_path)
            if db_dir and not os.path.exists(db_dir):
                os.makedirs(db_dir, exist_ok=True)

        self.engine = create_engine(
            db_url, connect_args={"check_same_thread": False} if db_url.startswith("sqlite") else {}
        )
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine, expire_on_commit=False)

    @contextmanager
    def session_scope(self) -> Generator[Any, None, None]:
        """Provide a transactional scope around a series of operations."""
        session = self.Session()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def create_campaign(
        self, campaign_id: str, goal: str, project_type: str, budget_cap: float, gpu_hours_cap: float
    ) -> Campaign:
        with self.session_scope() as session:
            campaign = Campaign(
                id=campaign_id,
                goal=goal,
                project_type=project_type,
                budget_cap=budget_cap,
                gpu_hours_cap=gpu_hours_cap,
                status="planning",
            )
            session.add(campaign)
            session.flush()
            # Log audit
            audit = AuditLog(
                agent="System",
                action="create_campaign",
                details={
                    "campaign_id": campaign_id,
                    "goal": goal,
                    "project_type": project_type,
                    "budget_cap": budget_cap,
                    "gpu_hours_cap": gpu_hours_cap,
                },
                campaign_id=campaign_id,
            )
            session.add(audit)
            session.refresh(campaign)
            return campaign

    def get_campaign(self, campaign_id: str) -> Campaign | None:
        with self.session_scope() as session:
            return session.query(Campaign).filter(Campaign.id == campaign_id).first()

    def update_campaign_status(self, campaign_id: str, status: str) -> None:
        with self.session_scope() as session:
            campaign = session.query(Campaign).filter(Campaign.id == campaign_id).first()
            if campaign:
                campaign.status = status
                audit = AuditLog(
                    agent="System",
                    action="update_campaign_status",
                    details={"campaign_id": campaign_id, "status": status},
                    campaign_id=campaign_id,
                )
                session.add(audit)

    def get_stage(self, stage_name: str, campaign_id: str) -> StageStatus | None:
        with self.session_scope() as session:
            return (
                session.query(StageStatus)
                .filter(StageStatus.campaign_id == campaign_id, StageStatus.stage_name == stage_name)
                .first()
            )

    def set_stage_status(self, stage_name: str, campaign_id: str, status: str, **kwargs) -> None:
        with self.session_scope() as session:
            stage = (
                session.query(StageStatus)
                .filter(StageStatus.campaign_id == campaign_id, StageStatus.stage_name == stage_name)
                .first()
            )
            now = datetime.datetime.utcnow()
            if not stage:
                stage = StageStatus(
                    campaign_id=campaign_id,
                    stage_name=stage_name,
                    status=status,
                    started_at=now,
                )
                session.add(stage)
            else:
                stage.status = status
                if status in ("completed", "failed"):
                    stage.completed_at = now

            for key, val in kwargs.items():
                if hasattr(stage, key):
                    setattr(stage, key, val)

            audit = AuditLog(
                agent="System",
                action="set_stage_status",
                details={"stage_name": stage_name, "status": status, "kwargs": kwargs},
                campaign_id=campaign_id,
            )
            session.add(audit)

    def register_run(self, run_id: str, campaign_id: str, track_id: str = "", config: dict = None, team: str | None = None) -> Run:
        with self.session_scope() as session:
            run = Run(
                id=run_id,
                campaign_id=campaign_id,
                track_id=track_id,
                team=team,
                status="queued",
                config=config or {},
            )
            session.add(run)
            audit = AuditLog(
                agent="System",
                action="register_run",
                details={"run_id": run_id, "track_id": track_id, "team": team},
                campaign_id=campaign_id,
            )
            session.add(audit)
            session.flush()
            session.refresh(run)
            return run

    def create_run(self, campaign_id: str, pod_id: str, config: dict, status: str = "running") -> str:
        """Create a new run entry in registry, automatically generating a run_id."""
        import uuid
        run_id = f"run_{uuid.uuid4().hex[:8]}"
        with self.session_scope() as session:
            run = Run(
                id=run_id,
                campaign_id=campaign_id,
                track_id=pod_id,  # map pod_id to track_id or store in details
                status=status,
                config=config,
            )
            session.add(run)
            audit = AuditLog(
                agent="System",
                action="create_run",
                details={"run_id": run_id, "pod_id": pod_id, "status": status},
                campaign_id=campaign_id,
            )
            session.add(audit)
        return run_id

    def update_run(self, run_id: str, **kwargs) -> None:
        with self.session_scope() as session:
            run = session.query(Run).filter(Run.id == run_id).first()
            if run:
                # Map final_metrics to metrics if present
                if "final_metrics" in kwargs:
                    run.metrics = kwargs.pop("final_metrics")
                for key, val in kwargs.items():
                    if hasattr(run, key):
                        setattr(run, key, val)
                audit = AuditLog(
                    agent="System",
                    action="update_run",
                    details={"run_id": run_id, "updates": kwargs},
                    campaign_id=run.campaign_id,
                )
                session.add(audit)

    def log_run_metric(self, run_id: str, step: int, metrics: dict[str, Any]) -> None:
        """Append metric values at a specific training step."""
        with self.session_scope() as session:
            run = session.query(Run).filter(Run.id == run_id).first()
            if run:
                current_metrics = dict(run.metrics or {})
                current_metrics[f"step_{step}"] = metrics
                current_metrics.update(metrics)
                
                # Mark as modified for SQLAlchemy JSON change detection
                from sqlalchemy.orm.attributes import flag_modified
                run.metrics = current_metrics
                flag_modified(run, "metrics")

    def get_runs(self, campaign_id: str, status: str | None = None) -> list[Run]:
        with self.session_scope() as session:
            query = session.query(Run).filter(Run.campaign_id == campaign_id)
            if status:
                query = query.filter(Run.status == status)
            return query.all()

    def get_top_runs(self, campaign_id: str, metric_key: str, n: int = 3) -> list[Run]:
        with self.session_scope() as session:
            runs = session.query(Run).filter(Run.campaign_id == campaign_id, Run.status == "completed").all()
            def get_metric(run: Run) -> float:
                try:
                    return float(run.metrics.get(metric_key, float("inf") if "wer" in metric_key.lower() or "cer" in metric_key.lower() else float("-inf")))
                except (TypeError, ValueError):
                    return float("inf") if "wer" in metric_key.lower() or "cer" in metric_key.lower() else float("-inf")

            reverse = not ("wer" in metric_key.lower() or "cer" in metric_key.lower())
            sorted_runs = sorted(runs, key=get_metric, reverse=reverse)
            return sorted_runs[:n]

    def get_champion(self, campaign_id: str) -> Checkpoint | None:
        with self.session_scope() as session:
            return (
                session.query(Checkpoint)
                .filter(Checkpoint.campaign_id == campaign_id, Checkpoint.is_champion == True)
                .first()
            )

    def register_pod(
        self,
        pod_id: str,
        campaign_id: str,
        track_id: str = "",
        gpu_type: str = "",
        cost_per_hour: float = 0.0,
        expected_termination: str | datetime.datetime | None = None,
        status: str = "running",
    ) -> Pod:
        # Parse expected_termination if it's a string, or default to 24h from now if None
        if expected_termination is None:
            expected_termination = datetime.datetime.utcnow() + datetime.timedelta(hours=24)
        elif isinstance(expected_termination, str):
            val = expected_termination.replace("Z", "+00:00")
            try:
                expected_termination = datetime.datetime.fromisoformat(val)
            except ValueError:
                import dateutil.parser
                expected_termination = dateutil.parser.parse(val)

        with self.session_scope() as session:
            pod = Pod(
                id=pod_id,
                campaign_id=campaign_id,
                track_id=track_id,
                gpu_type=gpu_type,
                cost_per_hour=cost_per_hour,
                expected_termination=expected_termination,
                status=status,
                connection_info={},
            )
            session.add(pod)
            audit = AuditLog(
                agent="System",
                action="register_pod",
                details={
                    "pod_id": pod_id,
                    "gpu_type": gpu_type,
                    "cost_per_hour": cost_per_hour,
                    "expected_termination": expected_termination.isoformat(),
                    "status": status,
                },
                campaign_id=campaign_id,
            )
            session.add(audit)
            session.flush()
            session.refresh(pod)
            return pod

    def update_pod(self, pod_id: str, **kwargs) -> None:
        with self.session_scope() as session:
            pod = session.query(Pod).filter(Pod.id == pod_id).first()
            if pod:
                for key, val in kwargs.items():
                    if hasattr(pod, key):
                        setattr(pod, key, val)
                audit = AuditLog(
                    agent="System",
                    action="update_pod",
                    details={"pod_id": pod_id, "updates": kwargs},
                    campaign_id=pod.campaign_id,
                )
                session.add(audit)

    def update_pod_status(self, pod_id: str, status: str) -> None:
        self.update_pod(pod_id, status=status)

    def get_pod(self, campaign_id: str) -> dict[str, Any] | None:
        """Get connection and info details of a campaign's pod as a dictionary."""
        with self.session_scope() as session:
            pod = session.query(Pod).filter(Pod.campaign_id == campaign_id).first()
            if not pod:
                return None
            conn = pod.connection_info or {}
            return {
                "id": pod.id,
                "campaign_id": pod.campaign_id,
                "gpu_type": pod.gpu_type,
                "status": pod.status,
                "ssh_host": conn.get("ssh_host", ""),
                "ssh_port": conn.get("ssh_port", 22),
                "public_ip": conn.get("public_ip", ""),
                "expected_termination": pod.expected_termination.isoformat() if pod.expected_termination else "",
                "cost_per_hour": pod.cost_per_hour,
            }

    def get_active_pods(self, campaign_id: str | None = None) -> list[Pod]:
        with self.session_scope() as session:
            query = session.query(Pod).filter(Pod.status == "running")
            if campaign_id:
                query = query.filter(Pod.campaign_id == campaign_id)
            return query.all()

    def get_overdue_pods(self) -> list[Pod]:
        with self.session_scope() as session:
            now = datetime.datetime.utcnow()
            return (
                session.query(Pod)
                .filter(Pod.status == "running", Pod.expected_termination < now)
                .all()
            )

    def register_checkpoint(
        self,
        checkpoint_id: str,
        run_id: str,
        campaign_id: str,
        step: int,
        storage_path: str,
        model_hash: str | None = None,
        config_hash: str | None = None,
        dataset_manifest_hash: str | None = None,
        metrics: dict | None = None,
    ) -> Checkpoint:
        with self.session_scope() as session:
            checkpoint = Checkpoint(
                id=checkpoint_id,
                run_id=run_id,
                campaign_id=campaign_id,
                step=step,
                storage_path=storage_path,
                model_hash=model_hash,
                config_hash=config_hash,
                dataset_manifest_hash=dataset_manifest_hash,
                metrics=metrics or {},
                is_champion=False,
                status="retained",
                data_contamination_check="pending",
            )
            session.add(checkpoint)
            audit = AuditLog(
                agent="System",
                action="register_checkpoint",
                details={
                    "checkpoint_id": checkpoint_id,
                    "run_id": run_id,
                    "step": step,
                    "storage_path": storage_path,
                },
                campaign_id=campaign_id,
            )
            session.add(audit)
            session.flush()
            session.refresh(checkpoint)
            return checkpoint

    def promote_champion(self, checkpoint_id: str, campaign_id: str) -> None:
        with self.session_scope() as session:
            checkpoints = session.query(Checkpoint).filter(Checkpoint.campaign_id == campaign_id).all()
            for cp in checkpoints:
                cp.is_champion = (cp.id == checkpoint_id)
            audit = AuditLog(
                agent="System",
                action="promote_champion",
                details={"champion_checkpoint_id": checkpoint_id},
                campaign_id=campaign_id,
            )
            session.add(audit)

    def store_artifact(self, campaign_id: str, artifact_type: str, data: dict[str, Any], path: str | None = None) -> None:
        """Store serialized research spec or library inside database."""
        with self.session_scope() as session:
            artifact = (
                session.query(Artifact)
                .filter(Artifact.campaign_id == campaign_id, Artifact.artifact_type == artifact_type)
                .first()
            )
            if not artifact:
                artifact = Artifact(
                    campaign_id=campaign_id,
                    artifact_type=artifact_type,
                    data=data,
                    path=path,
                )
                session.add(artifact)
            else:
                artifact.data = data
                if path:
                    artifact.path = path
            audit = AuditLog(
                agent="System",
                action="store_artifact",
                details={"artifact_type": artifact_type, "path": path},
                campaign_id=campaign_id,
            )
            session.add(audit)

    def get_artifact(self, campaign_id: str, artifact_type: str) -> dict[str, Any] | None:
        """Get campaign artifact as dict."""
        with self.session_scope() as session:
            art = (
                session.query(Artifact)
                .filter(Artifact.campaign_id == campaign_id, Artifact.artifact_type == artifact_type)
                .first()
            )
            if not art:
                return None
            return {
                "campaign_id": art.campaign_id,
                "artifact_type": art.artifact_type,
                "data": art.data,
                "path": art.path,
            }

    def log_audit(self, agent: str, action: str, details: dict, campaign_id: str | None = None) -> None:
        with self.session_scope() as session:
            audit = AuditLog(
                agent=agent,
                action=action,
                details=details,
                campaign_id=campaign_id,
            )
            session.add(audit)

    def get_total_spend(self, campaign_id: str) -> float:
        with self.session_scope() as session:
            pods = session.query(Pod).filter(Pod.campaign_id == campaign_id).all()
            total = 0.0
            now = datetime.datetime.utcnow()
            for pod in pods:
                duration_hours = (now - pod.created_at).total_seconds() / 3600.0
                max_duration = (pod.expected_termination - pod.created_at).total_seconds() / 3600.0
                if pod.status != "running":
                    duration_hours = min(duration_hours, max_duration)
                total += max(0.0, duration_hours) * pod.cost_per_hour
            return total

    def get_total_gpu_hours(self, campaign_id: str) -> float:
        with self.session_scope() as session:
            runs = session.query(Run).filter(Run.campaign_id == campaign_id).all()
            return sum(run.gpu_hours for run in runs)
