"""Module 5 adapter: guideline-based conclusion and advice draft for the team report (spec 2026-12-03).

Entry point: `generate(module5_input) -> dict`. It runs only against a local oMLX model.

Limits that the front end and the readers must know:
- Names. The de-identification finds a name after a label ("姓名："), before a title (王醫師, 先生, Dr. X) and
  from a dictionary. It cannot find a label-less name ("王小明胸痛", "病人王小明", "王 小 明"). The front end
  must forbid names in the indication and history fields (best: a choice list instead of free text).
- Dates. Dates in the common forms are masked or refused. Relative or spelled-out dates (民國一一二年三月四日,
  3月4日, 上週三) can pass. The input has no exam date and none is added.
- The checks compare words and numbers. They do not understand meaning. Chinese numerals (四十) and numbers
  without a listed unit are not checked. Passing the checks does not mean the content is right: a doctor
  must read every draft.
- Module 5 must not be connected to a cloud model. Only an arm with provider omlx, place local_omlx and
  thinking off is accepted.
"""
from __future__ import annotations

from cmr.module5.generate import generate

__all__ = ["generate"]
