"""Drafts a guideline-based conclusion and advice for the team report (module 5 adapter, spec 2026-12-03).

Entry point: `generate(module5_input) -> dict`. It runs only against a local oMLX model.

Limits that the front end and the readers must know:
- Names: the de-identification finds a name after a label ("姓名："), before a title (王醫師, 先生, Dr. X) and in a dictionary.
  It cannot find a name without a label ("王小明胸痛", "病人王小明", "王 小 明").
  The front end must forbid names in the indication and history fields. A choice list is best.
- Dates: dates in common forms are masked or refused. Relative or spelled-out dates can pass (民國一一二年三月四日, 3月4日, 上週三).
  The input has no exam date. The module adds none.
- The checks compare words and numbers. They do not understand meaning.
  They skip Chinese numerals (四十) and numbers without a listed unit.
  A passed check does not prove the content is right. A doctor must read every draft.
- Module 5 connects only to a local model by default. It accepts an arm with provider omlx, place local_omlx and thinking off. Only the web adapter sets allow_cloud=True for a cloud arm.
"""
from __future__ import annotations

from cmr.module5.generate import generate

__all__ = ["generate"]
