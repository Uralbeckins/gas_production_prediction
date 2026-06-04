"""Query processing package for Eclipse simulation event handling.

This package provides comprehensive query processing capabilities for Eclipse
reservoir simulation scenarios, including event management, parameter validation,
and integration with baseline simulation contexts.

Key Components:
    - QueryProcessor: Main query processing engine
    - Event management and validation systems
    - Excel/DataFrame query data processing
    - Baseline context integration
"""

from .process import QueryProcessor

__all__ = ["QueryProcessor"]
