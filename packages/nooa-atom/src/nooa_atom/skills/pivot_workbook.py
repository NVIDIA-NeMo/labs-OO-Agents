# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Create native XLSX pivots with task-side LibreOffice and inspect the saved package."""

import json
import os
import posixpath
import re
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree
from xml.sax.saxutils import escape
from zipfile import BadZipFile, ZipFile

_SHEET = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_REL_ID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
_CELL = r"[A-Z]{1,3}[1-9][0-9]{0,6}"
_AGGREGATIONS = frozenset({"sum", "count", "average", "max", "min"})
_LIBRARY_NS = 'xmlns:library="http://openoffice.org/2000/library"'
_XML_HEADER = '<?xml version="1.0" encoding="UTF-8"?>\n'
_DOCTYPE = '<!DOCTYPE {} PUBLIC "-//OpenOffice.org//DTD OfficeDocument 1.0//EN" "{}">\n'


def _relationships(book: ZipFile, part: str):
    directory, name = posixpath.split(part)
    try:
        data = book.read(posixpath.join(directory, "_rels", name + ".rels"))
    except KeyError:
        return {}
    return {
        link.attrib["Id"]: (
            posixpath.normpath(posixpath.join(directory, link.attrib["Target"])).lstrip("/"),
            link.attrib["Type"].rsplit("/", 1)[-1],
        )
        for link in ElementTree.fromstring(data)
        if link.get("TargetMode") != "External"
    }


def inspect(workbook: str):
    """Describe native pivots, their worksheet locations, and their worksheet data sources."""
    with ZipFile(workbook) as book:
        return _inspect_xlsx(book)


def _inspect_xlsx(book: ZipFile):
    def xml(path: str):
        return ElementTree.fromstring(book.read(path))

    workbook_part = "xl/workbook.xml"
    root = xml(workbook_part)
    links = _relationships(book, workbook_part)
    caches = {
        cache.attrib["cacheId"]: links[cache.attrib[_REL_ID]][0]
        for cache in root.findall(f"{_SHEET}pivotCaches/{_SHEET}pivotCache")
    }
    pivots = []
    for sheet in root.findall(f"{_SHEET}sheets/{_SHEET}sheet"):
        sheet_path = links[sheet.attrib[_REL_ID]][0]
        for table_path, relation in _relationships(book, sheet_path).values():
            if relation != "pivotTable":
                continue
            table = xml(table_path)
            cache = xml(caches[table.attrib["cacheId"]])
            source = cache.find(f"{_SHEET}cacheSource/{_SHEET}worksheetSource")
            location = table.find(f"{_SHEET}location")
            pivots.append(
                {
                    "name": table.attrib["name"],
                    "destination_sheet": sheet.attrib["name"],
                    "destination_range": location.get("ref") if location is not None else None,
                    "source_sheet": source.get("sheet") if source is not None else None,
                    "source_range": source.get("ref") if source is not None else None,
                }
            )
    return pivots


def _quote(text: str) -> str:
    if not isinstance(text, str) or not text or any(ord(char) < 32 for char in text):
        raise ValueError(
            "Pivot names, ranges, fields, and paths must be nonempty strings without control characters."
        )
    return '"' + text.replace('"', '""') + '"'


def _array(fields: list[str]) -> str:
    if not isinstance(fields, list):
        raise ValueError("Provide row, column, and filter fields as lists of header strings.")
    return "Array(" + ", ".join(map(_quote, fields)) + ")"


def _pivot_call(spec: dict, *, verify: bool) -> str:
    name = spec["name"]
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]{0,127}", name):
        raise ValueError(
            "Use a pivot name starting with a letter or underscore and containing letters, digits, dots or underscores."
        )
    source = spec["source_range"].upper().replace("$", "")
    destination = spec["destination_cell"].upper().replace("$", "")
    if not re.fullmatch(f"{_CELL}:{_CELL}", source) or not re.fullmatch(_CELL, destination):
        raise ValueError("Use an A1 source range including headers and an A1 destination cell.")
    common = ", ".join(map(_quote, (name, spec["source_sheet"], source, spec["destination_sheet"])))
    if verify:
        return f"VerifyPivot doc, {common}"
    values = spec["values"]
    if (
        not isinstance(values, dict)
        or not values
        or any(value not in _AGGREGATIONS for value in values.values())
    ):
        raise ValueError(
            "Give at least one data field with aggregation sum, count, average, min or max."
        )
    rows, columns, filters = (spec.get(key, []) for key in ("rows", "columns", "filters"))
    fields = [_array(group) for group in (rows, columns, filters, list(values))]
    names = [field for group in (rows, columns, filters, list(values)) for field in group]
    if len(names) != len(set(names)):
        raise ValueError("A source field can only occupy one pivot role.")
    operations = (
        "Array("
        + ", ".join(
            f"com.sun.star.sheet.GeneralFunction.{value.upper()}" for value in values.values()
        )
        + ")"
    )
    return f"AddPivot doc, {common}, {_quote(destination)}, {', '.join(fields)}, {operations}"


def _write_macro(profile: Path, code: str):
    basic = profile / "user" / "basic"
    standard = basic / "Standard"
    standard.mkdir(parents=True, exist_ok=True)
    (basic / "script.xlc").write_text(
        _XML_HEADER
        + _DOCTYPE.format("library:libraries", "libraries.dtd")
        + f'<library:libraries {_LIBRARY_NS} xmlns:xlink="http://www.w3.org/1999/xlink">'
        '<library:library library:name="Standard" '
        'library:link="false"/></library:libraries>',
        encoding="utf-8",
    )
    (standard / "script.xlb").write_text(
        _XML_HEADER
        + _DOCTYPE.format("library:library", "library.dtd")
        + f'<library:library {_LIBRARY_NS} library:name="Standard" library:readonly="false" '
        'library:passwordprotected="false"><library:element library:name="Pivot"/></library:library>',
        encoding="utf-8",
    )
    (standard / "Pivot.xba").write_text(
        _XML_HEADER
        + _DOCTYPE.format("script:module", "module.dtd")
        + '<script:module xmlns:script="http://openoffice.org/2000/script" script:name="Pivot" '
        f'script:language="StarBasic">{escape(code)}</script:module>',
        encoding="utf-8",
    )


def _office():
    return shutil.which("libreoffice") or shutil.which("soffice")


def create(workbook: str, output: str, pivots: list[dict]):
    """Write a copy with all requested pivots and verify it before publishing the destination file."""
    office = _office()
    if not office:
        raise ValueError("LibreOffice Calc is unavailable in the task environment.")
    source, destination = Path(workbook).resolve(strict=True), Path(output).absolute()
    if source.suffix.lower() != ".xlsx" or destination.suffix.lower() != ".xlsx":
        raise ValueError("Both input and output must be XLSX workbooks.")
    if not isinstance(pivots, list) or not pivots:
        raise ValueError("Provide a nonempty list of pivot specifications.")
    additions = "\n    ".join(_pivot_call(pivot, verify=False) for pivot in pivots)
    checks = "\n    ".join(_pivot_call(pivot, verify=True) for pivot in pivots)

    with TemporaryDirectory(prefix=".nooa-pivots-", dir=destination.parent) as folder:
        scratch = Path(folder)
        profile, result, status = (scratch / name for name in ("profile", "output.xlsx", "status"))
        command = [
            office,
            f"-env:UserInstallation={profile.as_uri()}",
            "--headless",
            "--nologo",
            "--nofirststartwizard",
        ]
        # Calc discovers application macros only after this private profile has initialized.
        setup = subprocess.run(
            [*command, "--terminate_after_init"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if setup.returncode:
            raise ValueError(
                setup.stderr.strip() or "LibreOffice could not initialize its scratch profile."
            )
        code = _MAIN.format(
            source=_quote(source.as_uri()),
            output=_quote(result.as_uri()),
            status=_quote(str(status)),
            additions=additions,
            checks=checks,
        )
        _write_macro(profile, code + _PIVOT_MACRO)
        process = subprocess.run(
            [*command, "macro:///Standard.Pivot.Run()"],
            capture_output=True,
            text=True,
            timeout=80,
        )
        outcome = (
            status.read_text(encoding="utf-8", errors="replace").strip() if status.exists() else ""
        )
        if process.returncode or outcome != "OK":
            raise ValueError(
                outcome or process.stderr.strip() or "LibreOffice did not finish creating pivots."
            )
        native = inspect(str(result))
        by_name = {pivot["name"]: pivot for pivot in native}
        verified = []
        for spec in pivots:
            saved = by_name.get(spec["name"])
            if (
                not saved
                or any(saved[key] != spec[key] for key in ("source_sheet", "destination_sheet"))
                or (
                    (saved["source_range"] or "").upper().replace("$", "")
                    != spec["source_range"].upper().replace("$", "")
                )
            ):
                raise ValueError(
                    f"Saved PivotTable {spec['name']!r} does not reference the requested source range."
                )
            verified.append(saved)
        os.replace(result, destination)
    return {"workbook": str(destination), "refreshed_after_reopen": True, "pivots": verified}


_MAIN = """
Global failureDetail As String

Sub Run
    On Error GoTo Failed
    phase = "opening the input workbook"
    Dim load(2) As New com.sun.star.beans.PropertyValue
    load(0).Name = "Hidden"
    load(0).Value = True
    load(1).Name = "MacroExecutionMode"
    load(1).Value = com.sun.star.document.MacroExecMode.NEVER_EXECUTE
    load(2).Name = "UpdateDocMode"
    load(2).Value = com.sun.star.document.UpdateDocMode.NO_UPDATE
    doc = StarDesktop.loadComponentFromURL({source}, "_blank", 0, load())
    phase = "adding PivotTables"
    {additions}
    Dim save(0) As New com.sun.star.beans.PropertyValue
    save(0).Name = "FilterName"
    save(0).Value = "Calc MS Excel 2007 XML"
    phase = "saving the XLSX"
    doc.storeAsURL({output}, save())
    doc.close(True)
    phase = "reopening and refreshing PivotTables"
    doc = StarDesktop.loadComponentFromURL({output}, "_blank", 0, load())
    {checks}
    doc.setModified(False)
    doc.close(True)
    Open {status} For Output As #1
    Print #1, "OK"
    Close #1
    StarDesktop.terminate()
    Exit Sub
Failed:
    message = Error$
    If Len(failureDetail) > 0 Then message = failureDetail
    Open {status} For Output As #1
    Print #1, phase & ": " & message
    Close #1
    StarDesktop.terminate()
End Sub
"""

_PIVOT_MACRO = """
Sub Fail(message As String)
    failureDetail = message
    Error 1000
End Sub

Sub AddPivot(doc, name, sourceSheet, sourceRange, destinationSheet, destinationCell, rows, columns, filters, values, operations)
    source = doc.Sheets.getByName(sourceSheet).getCellRangeByName(sourceRange).getRangeAddress()
    If source.StartRow >= source.EndRow Then Fail "The source requires headers and at least one data row."
    For Each sheet In doc.Sheets
        If sheet.getDataPilotTables().hasByName(name) Then Fail "PivotTable already exists: " & name
    Next sheet
    If Not doc.Sheets.hasByName(destinationSheet) Then
        doc.Sheets.insertNewByName(destinationSheet, doc.Sheets.Count)
    End If
    target = doc.Sheets.getByName(destinationSheet)
    occupied = target.queryContentCells(com.sun.star.sheet.CellFlags.VALUE + _
        com.sun.star.sheet.CellFlags.DATETIME + com.sun.star.sheet.CellFlags.STRING + _
        com.sun.star.sheet.CellFlags.FORMULA).getRangeAddresses()
    cell = target.getCellRangeByName(destinationCell).getRangeAddress()
    address = target.getCellByPosition(cell.StartColumn, cell.StartRow).getCellAddress()
    tables = target.getDataPilotTables()
    desc = tables.createDataPilotDescriptor()
    desc.setSourceRange(source)
    fields = desc.getDataPilotFields()
    For Each field In rows
        fields.getByName(field).Orientation = com.sun.star.sheet.DataPilotFieldOrientation.ROW
    Next field
    For Each field In columns
        fields.getByName(field).Orientation = com.sun.star.sheet.DataPilotFieldOrientation.COLUMN
    Next field
    For Each field In filters
        fields.getByName(field).Orientation = com.sun.star.sheet.DataPilotFieldOrientation.PAGE
    Next field
    For i = LBound(values) To UBound(values)
        measure = fields.getByName(values(i))
        measure.Orientation = com.sun.star.sheet.DataPilotFieldOrientation.DATA
        measure.Function = operations(i)
    Next i
    tables.insertNewByName(name, address, desc)
    area = tables.getByName(name).getOutputRange()
    For Each cellRange In occupied
        If cellRange.StartColumn <= area.EndColumn And cellRange.EndColumn >= area.StartColumn And _
           cellRange.StartRow <= area.EndRow And cellRange.EndRow >= area.StartRow Then
            Fail "PivotTable " & name & " would overwrite existing cells."
        End If
    Next cellRange
End Sub

Sub VerifyPivot(doc, name, sourceSheet, sourceRange, destinationSheet)
    table = doc.Sheets.getByName(destinationSheet).getDataPilotTables().getByName(name)
    expected = doc.Sheets.getByName(sourceSheet).getCellRangeByName(sourceRange).getRangeAddress()
    actual = table.getSourceRange()
    If actual.Sheet <> expected.Sheet Or actual.StartColumn <> expected.StartColumn Or _
       actual.EndColumn <> expected.EndColumn Or actual.StartRow <> expected.StartRow Or _
       actual.EndRow <> expected.EndRow Then Fail "Wrong source range for " & name
    table.refresh()
End Sub
"""


def _main():
    action = sys.argv[1]
    data = json.loads(sys.argv[2])
    if action == "probe":
        result = {"available": _office() is not None, "backend": _office()}
    elif action == "create":
        result = create(**data)
    elif action == "inspect":
        result = inspect(**data)
    else:
        raise ValueError(f"Unsupported workbook operation {action!r}.")
    print(json.dumps(result))


if __name__ == "__main__":
    try:
        _main()
    except (
        ValueError,
        KeyError,
        OSError,
        TypeError,
        BadZipFile,
        ElementTree.ParseError,
        subprocess.TimeoutExpired,
    ) as error:
        raise SystemExit(str(error)) from None
