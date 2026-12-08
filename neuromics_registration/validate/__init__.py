"""Validators: each refines hits and decides pass / fail / undetermined against
refined nulls."""

from .bandrefine import BandRefiner, BandRefineResult
from .base import NullResult, Validator, Verdict
from .verifier import LEVELS, DescentVerifier
