"""One logger for the whole project. Every file does:  from app.logger import LOGGER

LOGGER.info(...)   normal messages and results
LOGGER.error(...)  something failed (exc_info=True adds the traceback)
"""
import logging
import sys

LOGGER = logging.getLogger("rag")
LOGGER.setLevel(logging.INFO)
LOGGER.propagate = False                     # do not print twice through the root logger

if not LOGGER.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(module)s: %(message)s"))
    LOGGER.addHandler(_handler)

# libraries that talk too much
for _name in ("httpx", "sentence_transformers", "urllib3", "huggingface_hub"):
    logging.getLogger(_name).setLevel(logging.WARNING)
