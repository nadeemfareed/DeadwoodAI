import ast
from pathlib import Path

def test_cwd_module_parses_and_centerline_unpack_is_valid():
    path = Path('deadwoodai/post/cwd_indicators.py')
    src = path.read_text(encoding='utf-8')
    ast.parse(src)
    assert '(out3, sum3), sum3' not in src
    assert 'out3, sum3 = compute_metrics_for_centerlines' in src
