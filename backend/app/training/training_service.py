import csv
import os
import threading
import uuid
from datetime import datetime

from app.config.settings import settings
from app.core.logger import get_logger
from app.database.session import SessionLocal
from app.entity.db_models import TrainingMetric, TrainingTask

logger = get_logger(__name__)
_running_tasks: dict = {}
_running_lock = threading.Lock()


def _safe_float(value) -> float:
    if value is None or value == "":
        return None or 0
    try:
        return float(value)
    except (ValueError, TypeError):
        return None or 0


class TrainingService:
    @staticmethod
    def start_training(
        db,
        user_id: int,
        scene_id: int,
        config: dict,
    ) -> TrainingTask:
        task_uuid = str(uuid.uuid4())[:8]
        data_yaml = config.get("data_yaml")
        dataset_path = config.get("dataset_path", "")
        if not data_yaml and dataset_path:
            yaml_candidate = os.path.join(dataset_path, "data.yaml")
            if os.path.exists(yaml_candidate):
                data_yaml = yaml_candidate
        task = TrainingTask(
            user_id=user_id,
            scene_id=scene_id,
            task_uuid=task_uuid,
            status="pending",
            model_name=config.get("model_name", "yolo11n"),
            epochs=config.get("epochs", 50),
            img_size=config.get("img_size", 640),
            batch_size=config.get("batch_size", 8),
            device=config.get("device", "cpu"),
            optimizer=config.get("optimizer", "SGD"),
            lr0=config.get("lr0", 0.01),
            augment_config=config.get("augment_config"),
            dataset_path=dataset_path,
            data_yaml=data_yaml,
        )
        db.add(task)
        db.commit()
        db.refresh(task)
        thread = threading.Thread(
            target=TrainingService._run_training,
            args=(task.id, task.task_uuid, config),
            daemon=True,
            name=f"train-{task_uuid}",
        )
        thread.start()
        logger.info(
            "训练任务已启动:task_id=%d, uuid=%s, model=%s, epochs=%d",
            task.id,
            task_uuid,
            task.model_name,
            task.epochs,
        )
        return task

    @staticmethod
    def _run_training(task_id: int, task_uuid: str, config: dict):
        db = SessionLocal()
        try:
            task = db.query(TrainingTask).filter(TrainingTask.id == task_id).first()
            if not task:
                logger.error("训练任务不存在:task_id=%d", task_id)
                return
            task.status = "running"  # type: ignore
            task.started_at = datetime.now()  # type: ignore
            db.commit()
            from ultralytics import YOLO

            model_name = config.get("model_name", "yolo11n")
            logger.info("加载预训练模型:%s(首次使⽤将⾃动下载)", model_name)
            model = YOLO(model_name)
            with _running_lock:
                _running_tasks[task_uuid] = model
            data_yaml = config.get("data_yaml", "")
            if not data_yaml:
                dataset_path = config.get("dataset_path", "")
                data_yaml = os.path.join(dataset_path, "data.yaml")
                if not os.path.exists(data_yaml):
                    raise FileNotFoundError(f"data.yaml 不存在:{data_yaml}")
            data_yaml_dir = os.path.dirname(data_yaml)
            original_cwd = os.getcwd()
            with open(data_yaml, "r", encoding="utf-8") as f:
                original_content = f.read()
            modified_content = original_content.replace(
                "path: .", f"path: {data_yaml_dir}"
            )
            with open(data_yaml, "w", encoding="utf-8") as f:
                f.write(modified_content)
            logger.info(f"临时修改 data.yaml path 为绝对路径:{data_yaml_dir}")
            train_kwargs = {
                "data": data_yaml,
                "epochs": config.get("epochs", 50),
                "imgsz": config.get("img_size", 640),
                "batch": config.get("batch_size", 8),
                "device": config.get("device", "cpu"),
                "optimizer": config.get("optimizer", "SGD"),
                "lr0": config.get("lr0", 0.01),
                "project": os.path.join(original_cwd, settings.TRAIN_OUTPUT_DIR),
                "name": f"task_{task_uuid}",
                "exist_ok": True,
                "verbose": True,
                "save": True,
                "plots": False,
            }

            def on_train_epoch_end(trainer):
                try:
                    epoch = trainer.epoch + 1
                    metrics = trainer.metrics or {}

                    metric_record = TrainingMetric(
                        task_id=task_id,
                        epoch=epoch,
                        box_loss=float(
                            metrics.get("metrics/box_loss", 0)
                            if isinstance(metrics, dict)
                            else 0
                        ),
                        cls_loss=float(
                            metrics.get("metrics/cls_loss", 0)
                            if isinstance(metrics, dict)
                            else 0
                        ),
                        dfl_loss=float(
                            metrics.get("metrics/dfl_loss", 0)
                            if isinstance(metrics, dict)
                            else 0
                        ),
                        precision=float(
                            metrics.get("metrics/precision(B)", 0)
                            if isinstance(metrics, dict)
                            else 0
                        ),
                        recall=float(
                            metrics.get("metrics/recall(B)", 0)
                            if isinstance(metrics, dict)
                            else 0
                        ),
                        map50=float(
                            metrics.get("metrics/mAP50(B)", 0)
                            if isinstance(metrics, dict)
                            else 0
                        ),
                        map50_95=float(
                            metrics.get("metrics/mAP50-95(B)", 0)
                            if isinstance(metrics, dict)
                            else 0
                        ),
                    )
                    db.add(metric_record)
                    total_epochs = config.get("epochs", 50)
                    task.current_epoch = epoch
                    task.progress = int((epoch / total_epochs) * 100)  # type: ignore
                    db.commit()
                    logger.debug(
                        "训练进度:task=%s epoch=%d/%d box_loss=%.4f",
                        task_uuid,
                        epoch,
                        total_epochs,
                        metric_record.box_loss or 0,
                    )
                except Exception as e:
                    logger.warning("训练回调异常(不影响训练):%s", str(e))
                    db.rollback()

            model.add_callback("on_train_epoch_end", on_train_epoch_end)
            logger.info(
                "开始训练:data=%s, epochs=%d", data_yaml, train_kwargs["epochs"]
            )
            model.train(**train_kwargs)
            task.status = "completed"  # type: ignore
            task.progress = 100  # type: ignore
            task.current_epoch = config.get("epochs", 50)
            task.completed_at = datetime.now()  # type: ignore
            db.commit()
            project_path = os.path.join(original_cwd, settings.TRAIN_OUTPUT_DIR)
            TrainingService._parse_final_results(
                db, task_id, task_uuid, config, project_path
            )
            logger.info("训练完成:task_id=%d, uuid=%s", task_id, task_uuid)
        except FileNotFoundError as e:
            logger.error("训练⽂件缺失:task_id=%d, error=%s", task_id, str(e))
            task.status = "failed"  # type: ignore
            task.error_message = str(e)  # type: ignore
            db.commit()
        except Exception as e:
            logger.error(
                "训练异常:task_id=%d, error=%s", task_id, str(e), exc_info=True
            )
            task.status = "failed"  # type: ignore
            task.error_message = str(e)[:2000]  # type: ignore
            db.commit()
        finally:
            try:
                with open(data_yaml, "w", encoding="utf-8") as f:
                    f.write(original_content)
                logger.info("恢复 data.yaml 原始内容")
            except Exception:
                pass
            try:
                os.chdir(original_cwd)
                logger.info(f"恢复工作⽬录:{original_cwd}")
            except Exception:
                pass
            with _running_lock:
                _running_tasks.pop(task_uuid, None)
            db.close()

    @staticmethod
    def _parse_final_results(
        db, task_id: int, task_uuid: str, config: dict, project_path: str | None = None
    ):
        if project_path is None:
            project_path = settings.TRAIN_OUTPUT_DIR
        results_csv = os.path.join(
            str(project_path),
            f"task_{task_uuid}",
            "results.csv",
        )
        if not os.path.exists(results_csv):
            logger.warning("results.csv 不存在:%s", results_csv)
            return
        try:
            existing_epochs = set()
            existing = (
                db.query(TrainingMetric).filter(TrainingMetric.task_id == task_id).all()
            )
            for m in existing:
                existing_epochs.add(m.epoch)
            with open(results_csv, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    row = {k.strip(): v.strip() for k, v in row.items()}
                    epoch = int(row.get("epoch", 0)) + 1
                    if epoch in existing_epochs:
                        continue
                    metric = TrainingMetric(
                        task_id=task_id,
                        epoch=epoch,
                        box_loss=_safe_float(row.get("train/box_loss", "")),
                        cls_loss=_safe_float(row.get("train/cls_loss", "")),
                        dfl_loss=_safe_float(row.get("train/dfl_loss", "")),
                        precision=_safe_float(row.get("metrics/precision(B)", "")),
                        recall=_safe_float(row.get("metrics/recall(B)", "")),
                        map50=_safe_float(row.get("metrics/mAP50(B)", "")),
                        map50_95=_safe_float(row.get("metrics/mAP50-95(B)", "")),
                        lr=_safe_float(row.get("lr/pg0", "")),
                    )
                    db.add(metric)
                    db.commit()
            logger.info("results.csv 解析完成,指标已补充到数据库")
        except Exception as e:
            logger.warning("results.csv 解析异常(不影响训练结果):%s", str(e))
            db.rollback()

    @staticmethod
    def get_training_status(db, task_id: int) -> dict:
        task = db.query(TrainingTask).filter(TrainingTask.id == task_id).first()
        if not task:
            return {"error": "训练任务不存在"}
        latest_metric = (
            db.query(TrainingMetric)
            .filter(TrainingMetric.task_id == task_id)
            .order_by(TrainingMetric.epoch.desc())
            .first()
        )
        with _running_lock:
            is_running = task.task_uuid in _running_tasks
        return {
            "task": {
                "id": task.id,
                "task_uuid": task.task_uuid,
                "status": task.status,
                "model_name": task.model_name,
                "epochs": task.epochs,
                "current_epoch": task.current_epoch,
                "progress": task.progress,
                "device": task.device,
                "batch_size": task.batch_size,
                "img_size": task.img_size,
                "started_at": str(task.started_at) if task.started_at else None,
                "completed_at": str(task.completed_at) if task.completed_at else None,
                "error_message": task.error_message,
            },
            "latest_metric": {
                "epoch": latest_metric.epoch,
                "box_loss": latest_metric.box_loss,
                "cls_loss": latest_metric.cls_loss,
                "dfl_loss": latest_metric.dfl_loss,
                "precision": latest_metric.precision,
                "recall": latest_metric.recall,
                "map50": latest_metric.map50,
                "map50_95": latest_metric.map50_95,
                "lr": latest_metric.lr,
            }
            if latest_metric
            else None,
            "is_running": is_running,
        }

    @staticmethod
    def get_training_metrics(db, task_id: int) -> list:
        metrics = (
            db.query(TrainingMetric)
            .filter(TrainingMetric.task_id == task_id)
            .order_by(TrainingMetric.epoch.asc())
            .all()
        )
        return [
            {
                "epoch": m.epoch,
                "box_loss": m.box_loss,
                "cls_loss": m.cls_loss,
                "dfl_loss": m.dfl_loss,
                "precision": m.precision,
                "recall": m.recall,
                "map50": m.map50,
                "map50_95": m.map50_95,
                "lr": m.lr,
            }
            for m in metrics
        ]

    @staticmethod
    def stop_training(db, task_id: int) -> dict:
        task = db.query(TrainingTask).filter(TrainingTask.id == task_id).first()
        if not task:
            return {"error": "训练任务不存在"}
        if task.status != "running":
            return {"error": f"任务当前状态为 {task.status},无法停⽌"}
        with _running_lock:
            model = _running_tasks.get(task.task_uuid)
            if model:
                try:
                    model.trainer.stop()
                except Exception as e:
                    logger.warning("停⽌训练异常:%s", str(e))
        task.status = "cancelled"
        task.completed_at = datetime.now()
        db.commit()
        logger.info("训练任务已停⽌:task_id=%d", task_id)
        return {"message": "训练任务已停⽌", "task_id": task_id}

    @staticmethod
    def get_task_list(db, user_id: int = None, limit: int = 20) -> list:  # type: ignore
        query = db.query(TrainingTask)
        if user_id:
            query = query.filter(TrainingTask.user_id == user_id)
        tasks = query.order_by(TrainingTask.created_at.desc()).limit(limit).all()
        return [
            {
                "id": t.id,
                "task_uuid": t.task_uuid,
                "status": t.status,
                "model_name": t.model_name,
                "epochs": t.epochs,
                "current_epoch": t.current_epoch,
                "progress": t.progress,
                "device": t.device,
                "created_at": str(t.created_at),
                "started_at": str(t.started_at) if t.started_at else None,
                "completed_at": str(t.completed_at) if t.completed_at else None,
            }
            for t in tasks
        ]

    @staticmethod
    def parse_results_csv(results_csv_path: str) -> list:
        metrics = []
        if not os.path.exists(results_csv_path):
            return metrics
        with open(results_csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                row = {k.strip(): v.strip() for k, v in row.items()}
                metrics.append(
                    {
                        "epoch": int(row.get("epoch", 0)) + 1,
                        "box_loss": _safe_float(row.get("train/box_loss", "")),
                        "cls_loss": _safe_float(row.get("train/cls_loss", "")),
                        "dfl_loss": _safe_float(row.get("train/dfl_loss", "")),
                        "precision": _safe_float(row.get("metrics/precision(B)", "")),
                        "recall": _safe_float(row.get("metrics/recall(B)", "")),
                        "map50": _safe_float(row.get("metrics/mAP50(B)", "")),
                        "map50_95": _safe_float(row.get("metrics/mAP50-95(B)", "")),
                        "lr": _safe_float(row.get("lr/pg0", "")),
                    }
                )
        return metrics


training_service = TrainingService()
