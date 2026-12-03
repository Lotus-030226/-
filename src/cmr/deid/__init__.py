"""Local de-identification tools for medical and text files.

Known limits. A run and a check cannot find everything; read these before use.
- Names are found only after labels (姓名：, Name:, 主治醫師：, ...), in name
  columns and keys, in Markdown name cells, in DICOM PatientName, and in the
  --dict file. A run collects these names over the whole batch (in memory only)
  and replaces them in every file. Other names are not found: a contact person
  in free text, "Dr. X" without a label, a bare first name. Put such names in
  the --dict file.
- A standalone "cmr deid check" without --dict cannot prove that names are
  gone. Zero hits mean only that no known pattern or label value remains.
- A label value ends at the next label, a comma, a full stop, or (in CJK text)
  a space: "Name: Sample, Jane" replaces "Sample" only.
- Dates with a month and a year only ("2023年3月", "March 2023") are not
  replaced.
- Instance UIDs that were under 2.25 in the original file look the same as
  remapped UIDs. A standalone check cannot tell them apart; only a run
  guarantees that every instance UID is remapped.
- Burned-in pixel text is not checked. DICOM files that can have it, all PNG,
  JPEG, and TIFF files, and DICOM bits outside BitsStored get a review line.
  Text in JPEG-family DICOM pixel data headers (COM, APPn) fails the file.
- Medical record numbers without a label and with fewer than 6 digits are not
  replaced (labelled ones, such as "MRN: 1234", are).
"""
from __future__ import annotations

from cmr.deid.report import DeidReport, FileResult
from cmr.deid.tokens import TokenStore

__all__ = [
    "DeidReport",
    "FileResult",
    "TokenStore",
]
