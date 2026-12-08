"""Validators: each refines hits and decides pass / fail / undetermined against refined nulls."""
from .base import NullResult, Validator, Verdict
from .verifier import LEVELS, DescentVerifier
from .bandrefine import BandRefiner, BandRefineResult
