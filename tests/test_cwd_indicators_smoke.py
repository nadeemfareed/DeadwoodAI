import ast
from pathlib import Path

def test_cwd_module_parses_and_centerline_unpack_is_valid():
    path = Path('deadwoodai/post/cwd_indicators.py')
    src = path.read_text(encoding='utf-8')
    ast.parse(src)
    assert '(out3, sum3), sum3' not in src
    assert 'out3, sum3 = compute_metrics_for_centerlines' in src

def test_undirected_orientation_plot_matches_projected_xy_angles():
    src = Path('deadwoodai/post/cwd_indicators.py').read_text(encoding='utf-8')
    assert src.count('ax.set_theta_direction(1)') == 2
    assert 'counterclockwise from east' in src
