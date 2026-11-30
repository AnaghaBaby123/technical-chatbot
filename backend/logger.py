import logging
import os
from pathlib import Path



def get_logger(name, log_file):

    LOG_DIR = "/app/output/logs"
    Path(LOG_DIR).mkdir(exist_ok=True, parents=True)
 

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    # Remove existing handlers
    logger.handlers.clear()
    handler = logging.FileHandler(f"{LOG_DIR}/{log_file}")
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(message)s"
    )
    handler.setFormatter(formatter)

    logger.addHandler(handler)

    return logger