"""ASGI entry point kept separate from the side-effect-free application factory."""

from predictive_observability.api import create_app
from predictive_observability.logging_utils import configure_logging
from predictive_observability.settings import get_settings

settings = get_settings()
configure_logging(settings.log_level)
app = create_app(settings)
