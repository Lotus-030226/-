"""Provides local de-identification tools for medical and text files.

Known limits. A run and a check cannot find everything. Read this list before use.
- The tool finds names only in these places:
  - after labels (姓名：, Name:, 主治醫師：)
  - in name columns and keys
  - in Markdown name cells
  - in DICOM PatientName
  - in the --dict file
- A run collects these names over the whole batch. It replaces them in every file.
- The names stay in memory only.
- The tool does not find other names:
  - a contact person in free text
  - "Dr. X" without a label
  - a bare first name
  Put such names in the --dict file.
- A standalone "cmr deid check" without --dict cannot prove that names are gone.
  Zero hits mean only that no known pattern or label value remains.
- A label value ends at the next label, a comma, or a full stop.
  In CJK text, it also ends at a space.
  "Name: Sample, Jane" replaces "Sample" only.
- The tool does not replace dates with a month and a year only
  ("2023年3月", "March 2023").
- Instance UIDs under 2.25 in the original file look the same as remapped UIDs.
  A standalone check cannot tell them apart.
  Only a run remaps every instance UID.
- The tool does not check burned-in pixel text. These files get a review line:
  - DICOM files that can have burned-in text
  - all PNG, JPEG, and TIFF files
  - DICOM bits outside BitsStored
- Text in JPEG-family DICOM pixel data headers (COM, APPn) fails the file.
- The tool does not replace medical record numbers that have no label and fewer than 6 digits.
  It replaces labelled ones, such as "MRN: 1234".
"""
from __future__ import annotations

from cmr.deid.report import DeidReport, FileResult
from cmr.deid.tokens import TokenStore

__all__ = [
    "DeidReport",
    "FileResult",
    "TokenStore",
]
