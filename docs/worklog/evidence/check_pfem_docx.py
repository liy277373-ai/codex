"""Inspect the delivered PFEM Word file without Microsoft Office or third-party packages."""
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json
import sys
import xml.etree.ElementTree as ET

root = Path(__file__).resolve().parents[3]
path = Path(sys.argv[1]) if len(sys.argv) > 1 else root / 'output/PFEM段落对照_11磅/PFEM_全文段落中英对照_11磅.docx'
ns = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
      'm': 'http://schemas.openxmlformats.org/officeDocument/2006/math',
      'wp': 'http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing'}
with ZipFile(path) as archive:
    document = ET.fromstring(archive.read('word/document.xml'))
    styles = ET.fromstring(archive.read('word/styles.xml'))
maths = document.findall('.//m:oMath', ns)
tables = document.findall('.//w:tbl', ns)
drawings = document.findall('.//wp:inline', ns)
fills = [node.get('{'+ns['w']+'}fill') for node in document.findall('.//w:pPr/w:shd', ns)]
sizes = sorted({node.get('{'+ns['w']+'}val') for node in document.findall('.//w:rPr/w:sz', ns)})
labels = [''.join(p.itertext()) for p in document.findall('.//w:p', ns)]
expected_labels = [str(i) for i in range(1, 16)] + ['A.1']
for section, count in [('B', 24), ('C', 14), ('D', 9), ('E', 5)]:
    expected_labels += [f'{section}.{i}' for i in range(1, count+1)]
missing = [label for label in expected_labels if not any('('+label+')' in text for text in labels)]
assert len(maths) == 70
assert len(tables) == 2
assert len(drawings) == 26
assert fills.count('E3EDF4') == 291
assert fills.count('F1F6FA') == 297
assert set(sizes) <= {'22'}, sizes
assert not missing, missing
assert not any('&' in (node.text or '') for math in maths for node in math.findall('.//m:t', ns))
default_size = styles.find('w:docDefaults/w:rPrDefault/w:rPr/w:sz', ns)
assert default_size.get('{'+ns['w']+'}val') == '22'
used_styles = {node.get('{'+ns['w']+'}val') for node in document.findall('.//w:pStyle', ns)}
for style in styles.findall('w:style', ns):
    if style.get('{'+ns['w']+'}styleId') in used_styles:
        size = style.find('w:rPr/w:sz', ns)
        assert size is None or size.get('{'+ns['w']+'}val') == '22'
report = {'file': str(path.relative_to(root)), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
          'bytes': path.stat().st_size, 'native_equations': len(maths), 'numbered_equations': len(expected_labels),
          'editable_tables': len(tables), 'scientific_figures': len(drawings),
          'english_paragraphs': fills.count('E3EDF4'), 'chinese_paragraphs_including_notes': fills.count('F1F6FA'),
          'font_size_pt': 11}
print(json.dumps(report, ensure_ascii=False, indent=2))
