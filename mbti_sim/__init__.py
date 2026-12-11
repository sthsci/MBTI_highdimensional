"""Simulate MBTI-style questionnaires and analyse them like single-cell data."""
from .items import ItemBank, make_item_bank
from .model import Population, simulate
from .types import NAMES, SIGNS, TYPE_TABLE, prior_weights, type_index

__all__ = ["ItemBank", "make_item_bank", "Population", "simulate",
           "NAMES", "SIGNS", "TYPE_TABLE", "prior_weights", "type_index"]
