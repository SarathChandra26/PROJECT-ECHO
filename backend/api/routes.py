"""FastAPI router and application factory for PROJECT ECHO."""
from __future__ import annotations

import os
import threading
from typing import Any, Dict, Optional

from fastapi import APIRouter, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.database.db import DatabaseManager
from backend.lstm.predict import MovementPredictor
from backend.lstm.preprocessing import MOVEMENT_CLASSES, SEQUENCE_LENGTH, build_sequences_from_records
from backend.lstm.train import (
    DEFAULT_MODELS_DIR,
    MIN_SEQUENCES_REQUIRED,
    load_saved_metadata,
    train_lstm_model,
)
from .schemas import (
    PredictionRequest,
    RecordBatchRequest,
    SessionEndRequest,
    SessionStartRequest,
    TrainingStartRequest,
)


class TrainingCoordinator:
    """Manages background LSTM training state safely across requests."""

    def __init__(self, db: DatabaseManager, predictor: MovementPredictor, models_dir: str) -> None:
        self.db = db
        self.predictor = predictor
        self.models_dir = models_dir
        self._lock = threading.RLock()
        self._thread: Optional[threading.Thread] = None
        self.state: Dict[str, Any] = {
            "status": "idle",  # idle | running | completed | failed | insufficient_data
            "current_epoch": 0,
            "total_epochs": 0,
            "train_loss": None,
            "val_loss": None,
            "val_accuracy": None,
            "history": [],
            "dataset_size": 0,
            "num_sequences": 0,
            "message": "Ready.",
            "error": None,
            "latest_result": None,
        }

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self.state)

    def start_training(self, req: TrainingStartRequest) -> Dict[str, Any]:
        with self._lock:
            if self.state["status"] == "running":
                return dict(self.state)

            records = self.db.fetch_movement_records(
                session_id=req.session_id if req.scope == "session" else None
            )
            X, _, _ = build_sequences_from_records(records, seq_length=SEQUENCE_LENGTH)
            num_seq = int(len(X))
            dataset_size = len(records)

            if num_seq < MIN_SEQUENCES_REQUIRED:
                msg = (
                    f"Insufficient gameplay data to train LSTM: {dataset_size} samples "
                    f"({num_seq} sequences). Need at least {MIN_SEQUENCES_REQUIRED} sequences "
                    f"(~{MIN_SEQUENCES_REQUIRED + SEQUENCE_LENGTH} samples)."
                )
                self.state.update(
                    {
                        "status": "insufficient_data",
                        "dataset_size": dataset_size,
                        "num_sequences": num_seq,
                        "current_epoch": 0,
                        "total_epochs": req.epochs,
                        "history": [],
                        "message": msg,
                        "error": msg,
                    }
                )
                return dict(self.state)

            self.state.update(
                {
                    "status": "running",
                    "current_epoch": 0,
                    "total_epochs": req.epochs,
                    "train_loss": None,
                    "val_loss": None,
                    "val_accuracy": None,
                    "history": [],
                    "dataset_size": dataset_size,
                    "num_sequences": num_seq,
                    "message": "Training PyTorch LSTM model...",
                    "error": None,
                }
            )

            def _worker() -> None:
                def _on_epoch(info: Dict[str, Any]) -> None:
                    with self._lock:
                        self.state["current_epoch"] = info["epoch"]
                        self.state["total_epochs"] = info["total_epochs"]
                        self.state["train_loss"] = info["train_loss"]
                        self.state["val_loss"] = info["val_loss"]
                        self.state["val_accuracy"] = info["val_accuracy"]
                        self.state["history"].append(info)

                try:
                    result = train_lstm_model(
                        records=records,
                        models_dir=self.models_dir,
                        session_id=req.session_id,
                        round_number=req.round_number,
                        epochs=req.epochs,
                        continue_training=req.continue_training,
                        progress_callback=_on_epoch,
                    )
                    self.db.insert_training_run(result)
                    self.predictor.reload()
                    with self._lock:
                        self.state["status"] = "completed"
                        self.state["message"] = (
                            f"Training complete (v{result['model_version']}): "
                            f"LSTM Acc={result['lstm_accuracy']:.1%}, "
                            f"Best Val Loss={result['best_val_loss']:.4f}"
                        )
                        self.state["latest_result"] = result
                except Exception as exc:
                    with self._lock:
                        self.state["status"] = "failed"
                        self.state["error"] = str(exc)
                        self.state["message"] = f"Training failed: {exc}"

            self._thread = threading.Thread(target=_worker, daemon=True)
            self._thread.start()
            return dict(self.state)

    def reset(self) -> None:
        with self._lock:
            self.state.update(
                {
                    "status": "idle",
                    "current_epoch": 0,
                    "total_epochs": 0,
                    "train_loss": None,
                    "val_loss": None,
                    "val_accuracy": None,
                    "history": [],
                    "dataset_size": 0,
                    "num_sequences": 0,
                    "message": "AI memory reset.",
                    "error": None,
                    "latest_result": None,
                }
            )


def create_app(
    db_path: Optional[str] = None,
    models_dir: Optional[str] = None,
) -> FastAPI:
    app = FastAPI(
        title="PROJECT ECHO Adaptive AI Backend",
        description="FastAPI + PyTorch LSTM backend for PROJECT ECHO – The Enemy Remembers",
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    resolved_models_dir = models_dir or os.environ.get("ECHO_MODELS_DIR", DEFAULT_MODELS_DIR)
    os.makedirs(resolved_models_dir, exist_ok=True)

    db = DatabaseManager(db_path=db_path)
    predictor = MovementPredictor(models_dir=resolved_models_dir)
    coordinator = TrainingCoordinator(db=db, predictor=predictor, models_dir=resolved_models_dir)

    app.state.db = db
    app.state.predictor = predictor
    app.state.coordinator = coordinator
    app.state.models_dir = resolved_models_dir

    router = APIRouter()

    @router.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "service": "project-echo-ai",
            "model_loaded": predictor.is_loaded,
            "model_version": predictor.model_version,
        }

    @router.post("/session/start")
    def start_session(req: SessionStartRequest) -> Dict[str, Any]:
        info = db.create_or_resume_session(
            session_id=req.session_id,
            round_number=req.round_number,
            notes=req.notes,
        )
        status = predictor.get_status()
        prev_path = db.get_previous_path_points(max_points=90) if predictor.is_loaded else []
        return {
            **info,
            "model_loaded": predictor.is_loaded,
            "model_version": predictor.model_version,
            "drone_assignments": status.get("drone_assignments", []),
            "visited_coin_route": status.get("visited_coin_route", []),
            "previous_path": prev_path,
        }

    @router.post("/session/end")
    def end_session(req: SessionEndRequest) -> Dict[str, Any]:
        return db.end_session(
            session_id=req.session_id,
            round_id=req.round_id,
            outcome=req.outcome,
            survival_time_sec=req.survival_time_sec,
            enemies_defeated=req.enemies_defeated,
        )

    @router.post("/gameplay/record")
    def record_gameplay(req: RecordBatchRequest) -> Dict[str, Any]:
        rows = [s.model_dump() for s in req.records]
        inserted = db.insert_movement_records(rows)
        total = db.count_movement_records()
        return {
            "inserted": inserted,
            "total_records": total,
            "min_sequences_required": MIN_SEQUENCES_REQUIRED,
        }

    @router.post("/training/start")
    def start_training(req: TrainingStartRequest) -> Dict[str, Any]:
        return coordinator.start_training(req)

    @router.get("/training/status")
    def training_status() -> Dict[str, Any]:
        return coordinator.get_status()

    @router.post("/prediction")
    def predict_movement(req: PredictionRequest) -> Dict[str, Any]:
        if req.last_prediction_id is not None and req.actual_class is not None:
            db.update_prediction_actual(req.last_prediction_id, req.actual_class)

        raw_records = [s.model_dump() for s in req.records]
        result = predictor.predict_from_records(raw_records)

        prediction_id: Optional[int] = None
        if result["model_loaded"] and result["confidence"] > 0.0:
            prediction_id = db.insert_prediction(
                session_id=req.session_id,
                round_number=req.round_number,
                timestamp_ms=req.timestamp_ms,
                predicted_class=result["predicted_class"],
                confidence=result["confidence"],
                probabilities=result["probabilities"],
                model_version=result["model_version"],
            )

        return {
            **result,
            "prediction_id": prediction_id,
        }

    @router.get("/model/status")
    def model_status() -> Dict[str, Any]:
        status = predictor.get_status()
        meta = load_saved_metadata(resolved_models_dir)
        total_records = db.count_movement_records()
        return {
            **status,
            "total_records": total_records,
            "min_sequences_required": MIN_SEQUENCES_REQUIRED,
            "sequence_length": SEQUENCE_LENGTH,
            "latest_metadata": meta,
        }

    @router.get("/metrics")
    def get_metrics(session_id: Optional[str] = Query(default=None)) -> Dict[str, Any]:
        runs = db.get_training_runs(limit=20)
        latest_run = runs[0] if runs else load_saved_metadata(resolved_models_dir)
        pred_stats = db.get_prediction_stats(session_id=session_id, limit=60)
        dist = db.get_movement_distribution(session_id=session_id)
        rounds = db.get_rounds_summary(limit=30)
        total_records = db.count_movement_records(session_id=session_id)

        movement_frequency = {
            MOVEMENT_CLASSES[i]: dist.get(i, 0) for i in range(len(MOVEMENT_CLASSES))
        }

        return {
            "model_status": predictor.get_status(),
            "total_records": total_records,
            "total_records_all": db.count_movement_records(),
            "latest_training": latest_run,
            "training_history": runs,
            "prediction_stats": pred_stats,
            "movement_frequency": movement_frequency,
            "rounds": rounds,
        }

    @router.post("/model/retrain")
    def retrain_model(req: Optional[TrainingStartRequest] = None) -> Dict[str, Any]:
        effective = req or TrainingStartRequest(continue_training=False)
        return coordinator.start_training(effective)

    @router.post("/model/reset")
    def reset_ai_memory() -> Dict[str, Any]:
        if coordinator.get_status()["status"] == "running":
            raise HTTPException(status_code=409, detail="Cannot reset AI memory while training is running.")

        removed_files = []
        if os.path.isdir(resolved_models_dir):
            for fname in os.listdir(resolved_models_dir):
                if fname.endswith(".pt") or fname == "echo_lstm_metadata.json":
                    fpath = os.path.join(resolved_models_dir, fname)
                    if os.path.isfile(fpath):
                        os.remove(fpath)
                        removed_files.append(fname)

        db_counts = db.reset_all()
        predictor.clear()
        coordinator.reset()
        return {
            "status": "reset",
            "removed_model_files": removed_files,
            "cleared_database_rows": db_counts,
        }

    app.include_router(router)

    # Serve compiled offline PC frontend build when available
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    dist_dir = os.path.join(repo_root, "frontend", "dist")
    if os.path.isdir(dist_dir) and os.path.isfile(os.path.join(dist_dir, "index.html")):
        app.mount("/", StaticFiles(directory=dist_dir, html=True), name="frontend")

    return app
