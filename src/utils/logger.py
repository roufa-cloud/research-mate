import sys
from pathlib import Path
from loguru import logger
from config.settings import settings


def setup_logger():
    """ Configure loguru logger with custom settings """
    
    # remove default handler
    logger.remove()
    
    # console handler with color
    logger.add(
        sys.stdout,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level=settings.LOG_LEVEL,
        colorize=True,
    )
    
    # file handler with rotation
    logger.add(
        settings.LOG_FILE,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        level=settings.LOG_LEVEL,
        rotation="10 MB",
        retention="1 week",
        compression="zip",
    )
    
    return logger


# initialize logger
log = setup_logger()


# Convenience functions
def log_info(message):
    """ log info message """
    log.info(message)


def log_error(message, exception=None):
    """ log error message with optional exception """
    if exception:
        log.error(f"{message} | Exception: {str(exception)}")
    else:
        log.error(message)


def log_warning(message):
    """ log warning message """
    log.warning(message)


def log_debug(message):
    """ log debug message """
    log.debug(message)


def log_success(message):
    """ log success message """
    log.success(message)