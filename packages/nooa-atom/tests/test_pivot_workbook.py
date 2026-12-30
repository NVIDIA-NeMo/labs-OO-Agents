# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from zipfile import ZipFile

from nooa_atom.skills.pivot_workbook import inspect


def test_inspect_resolves_pivot_objects_from_the_actual_workbook(tmp_path):
    path = tmp_path / "summary.xlsx"
    sheet_ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rels_ns = "http://schemas.openxmlformats.org/package/2006/relationships"
    doc_rel_ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    with ZipFile(path, "w") as book:
        book.writestr(
            "xl/workbook.xml",
            f'<workbook xmlns="{sheet_ns}" xmlns:r="{doc_rel_ns}">'
            '<sheets><sheet name="Summary" r:id="rId1"/></sheets>'
            '<pivotCaches><pivotCache cacheId="7" r:id="rId2"/></pivotCaches></workbook>',
        )
        book.writestr(
            "xl/_rels/workbook.xml.rels",
            f'<Relationships xmlns="{rels_ns}">'
            f'<Relationship Id="rId1" Type="{doc_rel_ns}/worksheet" Target="/xl/worksheets/sheet1.xml"/>'
            f'<Relationship Id="rId2" Type="{doc_rel_ns}/pivotCacheDefinition" '
            'Target="pivotCache/active.xml"/></Relationships>',
        )
        book.writestr(
            "xl/worksheets/_rels/sheet1.xml.rels",
            f'<Relationships xmlns="{rels_ns}"><Relationship Id="rId1" '
            f'Type="{doc_rel_ns}/pivotTable" Target="../pivotTables/actual.xml"/></Relationships>',
        )
        book.writestr(
            "xl/pivotTables/actual.xml",
            f'<pivotTableDefinition xmlns="{sheet_ns}" name="Totals" cacheId="7">'
            '<location ref="B2:D8"/></pivotTableDefinition>',
        )
        book.writestr("xl/pivotTables/unrelated.xml", "<orphan/>")
        book.writestr(
            "xl/pivotCache/active.xml",
            f'<pivotCacheDefinition xmlns="{sheet_ns}"><cacheSource type="worksheet">'
            '<worksheetSource sheet="Input" ref="A5:C30"/></cacheSource></pivotCacheDefinition>',
        )

    assert inspect(str(path)) == [
        {
            "name": "Totals",
            "destination_sheet": "Summary",
            "destination_range": "B2:D8",
            "source_sheet": "Input",
            "source_range": "A5:C30",
        }
    ]
