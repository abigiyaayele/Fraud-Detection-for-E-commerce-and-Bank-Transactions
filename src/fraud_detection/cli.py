"""Command line: download the data, train the models and serve the API."""

import argparse
import logging
import sys

from fraud_detection import config, data

logger = logging.getLogger(__name__)


def train() -> None:
    # Imported here so that `serve` and `download` do not load the plotting libraries.
    from fraud_detection import report, training

    settings = config.load_settings()
    shop, shop_parts, shop_model = training.train_ecommerce(
        config.DATA_DIR, config.MODEL_DIR, settings
    )
    bank, bank_parts, bank_model = training.train_bank(config.DATA_DIR, config.MODEL_DIR, settings)
    results = {"ecommerce": shop, "bank": bank}
    training.save_json(results, config.REPORT_DIR / "results.json")
    report.write_report(results, settings, config.REPORT_DIR)
    report.draw_figures(
        results,
        {"ecommerce": (shop_model, shop_parts["test"]), "bank": (bank_model, bank_parts["test"])},
        config.REPORT_DIR / "figures",
    )


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fraud-detection", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download", help="fetch and check the public datasets")
    commands.add_parser("train", help="compare models, write the report and save the models")
    serve = commands.add_parser("serve", help="start the scoring API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    options = parser.parse_args(arguments)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    try:
        if options.command == "download":
            data.download(config.DATA_DIR)
        elif options.command == "train":
            train()
        else:
            import uvicorn

            uvicorn.run("fraud_detection.api:app", host=options.host, port=options.port)
    except data.DataError as error:
        logger.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
