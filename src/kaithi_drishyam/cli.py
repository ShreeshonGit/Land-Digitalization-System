"""Command-line interface for Kaithi-Drishyam."""

import argparse
import json
import sys
from pathlib import Path

from loguru import logger
from kaithi_drishyam.recognition import MultilingualOCRError


def main() -> int:
    """Main entry point for the CLI."""
    parser = argparse.ArgumentParser(
        prog="kaithi-drishyam",
        description="OCR system for digitizing historical Kaithi script documents",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Process command
    process_parser = subparsers.add_parser("process", help="Process a document image")
    process_parser.add_argument("image", type=Path, help="Path to document image")
    process_parser.add_argument(
        "-o", "--output", type=Path, help="Output file path (default: stdout)"
    )
    process_parser.add_argument(
        "--format",
        choices=["text", "json"],
        default="text",
        help="Output format (default: text)",
    )
    process_parser.add_argument(
        "--language-mode",
        choices=["auto", "kaithi", "multilingual"],
        default="auto",
        help="OCR mode: auto, kaithi, or multilingual Latin/Devanagari (default: auto)",
    )

    # Server command
    server_parser = subparsers.add_parser("server", help="Start the API server")
    server_parser.add_argument(
        "--host", default="0.0.0.0", help="Host to bind to (default: 0.0.0.0)"
    )
    server_parser.add_argument(
        "--port", type=int, default=8000, help="Port to bind to (default: 8000)"
    )
    server_parser.add_argument(
        "--reload", action="store_true", help="Enable auto-reload for development"
    )

    # Train command
    train_parser = subparsers.add_parser("train", help="Train the CRNN model")
    train_parser.add_argument(
        "--data-dir", type=Path, required=True, help="Path to training data directory"
    )
    train_parser.add_argument(
        "--epochs", type=int, default=100, help="Number of training epochs"
    )
    train_parser.add_argument(
        "--batch-size", type=int, default=32, help="Training batch size"
    )

    # Evaluate command
    eval_parser = subparsers.add_parser("evaluate", help="Evaluate model accuracy")
    eval_parser.add_argument(
        "--test-dir", type=Path, required=True, help="Path to test data directory"
    )
    eval_parser.add_argument(
        "--model", type=Path, required=True, help="Path to model checkpoint"
    )

    # Seed Database command
    seed_parser = subparsers.add_parser("seed-db", help="Seed land records dataset into database")
    seed_parser.add_argument(
        "--csv", type=Path, default=None, help="Path to dataset CSV (default: data/raw/dataset 500.csv)"
    )

    # DB Stats command
    subparsers.add_parser("db-stats", help="Show database record counts and review status")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "process":
        return _process_document(args)
    elif args.command == "server":
        return _start_server(args)
    elif args.command == "train":
        return _train_model(args)
    elif args.command == "evaluate":
        return _evaluate_model(args)
    elif args.command == "seed-db":
        return _seed_database(args)
    elif args.command == "db-stats":
        return _db_stats(args)

    return 0


def _process_document(args: argparse.Namespace) -> int:
    """Process a single document image."""
    from kaithi_drishyam.pipeline import DocumentPipeline

    logger.info(f"Processing document: {args.image}")
    pipeline = DocumentPipeline(use_gpu=False, use_bhashini_denoiser=False)
    try:
        result = pipeline.process(args.image, language_mode=args.language_mode)
    except MultilingualOCRError as exc:
        logger.error(str(exc))
        logger.error("Install Tesseract OCR with the eng/hin language packs for multilingual mode.")
        return 1
    except RuntimeError as exc:
        logger.error(str(exc))
        return 1

    if args.format == "json":
        output_data = {
            "file": str(args.image),
            "lines_detected": len(result.processed_lines),
            "page_count": result.page_count,
            "language_mode": result.source_language_mode,
            "devanagari_text": result.transliteration_result.devanagari_text,
            "modern_hindi_text": result.final_text,
            "legal_mappings": result.transliteration_result.legal_term_mappings,
            "processing_time_sec": result.processing_time,
        }
        output_str = json.dumps(output_data, ensure_ascii=False, indent=2)
    else:
        output_str = result.final_text

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output_str, encoding="utf-8")
        logger.info(f"Results written to {args.output}")
    else:
        print(output_str)

    return 0


def _start_server(args: argparse.Namespace) -> int:
    """Start the API server."""
    import uvicorn

    logger.info(f"Starting server on {args.host}:{args.port}")
    uvicorn.run(
        "kaithi_drishyam.api.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


def _train_model(args: argparse.Namespace) -> int:
    """Train the CRNN recognition model."""
    from kaithi_drishyam.recognition import (
        CRNNTrainer,
        SyntheticDataGenerator,
        OCRDataset,
        collate_fn,
    )
    from torch.utils.data import DataLoader

    logger.info(f"Training model with data from: {args.data_dir}")
    generator = SyntheticDataGenerator(font_dir=args.data_dir / "fonts" if (args.data_dir / "fonts").exists() else None)
    splits = generator.create_dataset(size=max(50, args.batch_size * 5))
    
    train_loader = DataLoader(OCRDataset(splits["train"]), batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(OCRDataset(splits["val"]), batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    
    trainer = CRNNTrainer()
    for epoch in range(1, args.epochs + 1):
        loss = trainer.train_epoch(train_loader)
        metrics = trainer.evaluate(val_loader)
        logger.info(f"Epoch {epoch}/{args.epochs} - Loss: {loss:.4f} - Val Loss: {metrics['val_loss']:.4f} - CER: {metrics['cer']:.4f}")
    
    checkpoint_path = args.data_dir / "models" / "kaithi_crnn.pt"
    trainer.save_checkpoint(checkpoint_path)
    logger.info(f"Model saved to {checkpoint_path}")
    return 0


def _evaluate_model(args: argparse.Namespace) -> int:
    """Evaluate model accuracy."""
    from kaithi_drishyam.recognition import CRNNTrainer, SyntheticDataGenerator, OCRDataset, collate_fn
    from torch.utils.data import DataLoader

    logger.info(f"Evaluating model: {args.model}")
    trainer = CRNNTrainer()
    trainer.load_checkpoint(args.model)

    generator = SyntheticDataGenerator()
    test_samples = generator.create_dataset(size=50)["test"]
    test_loader = DataLoader(OCRDataset(test_samples), batch_size=8, shuffle=False, collate_fn=collate_fn)

    metrics = trainer.evaluate(test_loader)
    logger.info(f"Evaluation results - CER: {metrics['cer']:.4f} ({metrics['cer']*100:.1f}%), WER: {metrics['wer']:.4f} ({metrics['wer']*100:.1f}%)")
    return 0


def _seed_database(args: argparse.Namespace) -> int:
    """Seed the database from CSV."""
    from kaithi_drishyam.database.seeder import seed_records_from_csv
    logger.info("Seeding land records database...")
    total, inserted, skipped = seed_records_from_csv(csv_path=args.csv)
    logger.info(f"Database seeding completed: {inserted} inserted, {skipped} skipped (Total {total} rows).")
    return 0


def _db_stats(args: argparse.Namespace) -> int:
    """Display database statistics."""
    from kaithi_drishyam.database.session import get_db_context, init_db
    from kaithi_drishyam.database.repository import LandRecordRepository
    init_db()
    with get_db_context() as session:
        repo = LandRecordRepository(session)
        total = repo.count_records()
        needs_review = repo.count_records(validation_status="Needs Review")
        valid = repo.count_records(validation_status="Valid")
        conflicts = repo.count_records(conflict_type="Ownership Mismatch") + repo.count_records(conflict_type="Area Mismatch")
        logger.info("=== Database Statistics ===")
        logger.info(f"Total Records: {total}")
        logger.info(f"Valid Records: {valid}")
        logger.info(f"Needs Review / Human Verification: {needs_review}")
        logger.info(f"Conflict Records: {conflicts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
