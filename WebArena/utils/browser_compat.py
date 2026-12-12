"""Retry only an observed Playwright navigation race in reference validation."""

from functools import wraps
import logging
from typing import Callable

from playwright.sync_api import Error

NAVIGATION_RACE = "Unable to retrieve content because the page is navigating and changing the content"


def retry_navigation_validation(validate: Callable) -> Callable:
    @wraps(validate)
    def wrapped(self, page, chat_messages):
        for attempt in range(3):
            try:
                return validate(self, page, chat_messages)
            except Error as error:
                if NAVIGATION_RACE not in str(error) or attempt == 2:
                    raise
                logging.getLogger(__name__).warning(
                    "Reference validation hit a navigation race; retry %s/2 after page load", attempt + 1
                )
                page.wait_for_load_state("domcontentloaded", timeout=10000)
                page.wait_for_timeout(250)
        raise AssertionError("Unreachable validation retry state")
    return wrapped


def install_navigation_retry() -> None:
    from browsergym.webarena.task import GenericWebArenaTask

    if not getattr(GenericWebArenaTask.validate, "_rb_navigation_retry", False):
        wrapped = retry_navigation_validation(GenericWebArenaTask.validate)
        wrapped._rb_navigation_retry = True
        GenericWebArenaTask.validate = wrapped
