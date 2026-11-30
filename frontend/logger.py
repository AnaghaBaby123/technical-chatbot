import logging
import os

def get_logger(name, log_file):
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    # Remove existing handlers
    logger.handlers.clear()
    os.makedirs("logs", exist_ok=True)
    handler = logging.FileHandler(f"logs/{log_file}")
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(message)s"
    )
    handler.setFormatter(formatter)

    logger.addHandler(handler)

    return logger