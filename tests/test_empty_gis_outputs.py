import geopandas as gpd

from deadwoodai.post.cwd_indicators import run as run_cwd
from deadwoodai.post.postprocess_pipeline import run_pipeline
from deadwoodai.post.stats_and_viz import run_stats


def test_empty_candidates_still_produce_consistent_gis_reports(tmp_path):
    candidates = gpd.GeoDataFrame(
        {"geometry": gpd.GeoSeries([], crs="EPSG:32632")},
        geometry="geometry",
        crs="EPSG:32632",
    )
    input_path = tmp_path / "empty_candidates.gpkg"
    candidates.to_file(input_path, layer="candidates", driver="GPKG")
    refined = tmp_path / "refined"

    run_pipeline(
        input_path,
        refined,
        rect_fill_min=0.9,
        box_max_elong=3.0,
        box_min_area=10.0,
        max_area=250.0,
        max_wid=6.0,
        max_len=80.0,
        min_area=0.5,
        min_len=1.0,
        log_max_wid=2.5,
        min_lw=6.0,
        min_elong=6.0,
        max_compact=0.3,
        overlap_ratio=0.1,
        do_straighten=True,
        show_progress=False,
    )

    assert (refined / "logs_merged.shp").exists()
    assert (refined / "logs_merged_straightened.shp").exists()
    assert (refined / "logs_centerlines.shp").exists()

    run_stats(refined, report_dir=tmp_path / "reports" / "deadwood")
    run_cwd(
        refined / "logs_merged.shp",
        refined / "logs_merged_straightened.shp",
        refined / "logs_centerlines.shp",
        tmp_path / "reports" / "cwd",
        ripley=False,
        pdf=False,
    )
