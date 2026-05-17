# app/logger.py
# Loguru configuration — sets format, rotation policy, log file path

import os
import sys
from loguru import logger
from app.config import (
    LOG_PATH, LOG_ROTATION, LOG_RETENTION,
    LOG_COMPRESSION, LOG_LEVEL
)

# Ensure logs directory exists
os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

# Remove default handler
logger.remove()

# Console handler
logger.add(
    sys.stdout,
    format="{time:YYYY-MM-DD HH:mm:ss} | {level:<8} | {name}:{function}:{line} | {message}",
    level=LOG_LEVEL,
    colorize=True,
)

# File handler — rotating, compressed, thread-safe
logger.add(
    LOG_PATH,
    format="{time:YYYY-MM-DD HH:mm:ss} | {level:<8} | {name}:{function}:{line} | {message}",
    rotation=LOG_ROTATION,
    retention=LOG_RETENTION,
    compression=LOG_COMPRESSION,
    level=LOG_LEVEL,
    enqueue=True,  # thread-safe async logging
)

__all__ = ["logger"]
