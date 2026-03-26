from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterator, Optional

from openpyxl import load_workbook


@dataclass(frozen=True)
class RawMentionRow:
    row_id: int
    data: Dict[str, str]


def _cell_to_str(value) -> str:
    if value is None:
        return ""
    return str(value)


def iter_excel_rows(path: str, sheet_name: Optional[str] = None) -> Iterator[RawMentionRow]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    worksheet = workbook[sheet_name] if sheet_name else workbook[workbook.sheetnames[0]]
    rows = worksheet.iter_rows(values_only=True)
    header = [_cell_to_str(value) for value in next(rows)]
    for offset, row in enumerate(rows, start=2):
        values = [_cell_to_str(value) for value in row]
        payload = {
            header[index]: values[index] if index < len(values) else ""
            for index in range(len(header))
        }
        yield RawMentionRow(row_id=offset, data=payload)
