from deadwoodai.acquire.naip_download import (
    NAIPItemInfo,
    group_naip_acquisitions,
    select_best_acquisition,
)


def item(name, year, date, gsd):
    return NAIPItemInfo(
        item_id=name,
        year=year,
        gsd_m=gsd,
        href=f"https://example.test/{name}.tif",
        datetime_iso=f"{date}T00:00:00+00:00",
        date_label=date,
    )


def test_adjacent_tiles_same_date_are_one_acquisition():
    infos = [
        item("tile-a", 2023, "2023-07-12", 0.6),
        item("tile-b", 2023, "2023-07-12", 0.6),
    ]

    acqs = group_naip_acquisitions(infos)

    assert len(acqs) == 1
    assert acqs[0]["date"] == "2023-07-12"
    assert acqs[0]["n_source_tiles"] == 2


def test_different_dates_same_year_remain_separate():
    infos = [
        item("a", 2023, "2023-06-01", 0.6),
        item("b", 2023, "2023-08-01", 0.6),
    ]

    acqs = group_naip_acquisitions(infos)

    assert len(acqs) == 2
    assert [x["option"] for x in acqs] == ["A", "B"]


def test_best_prefers_resolution_before_recency():
    infos = [
        item("old-fine", 2021, "2021-07-01", 0.3),
        item("new-coarse", 2024, "2024-07-01", 0.6),
    ]

    best = select_best_acquisition(group_naip_acquisitions(infos))

    assert best["date"] == "2021-07-01"
    assert best["gsd_m"] == 0.3


def test_best_uses_newest_when_resolution_equal():
    infos = [
        item("old", 2021, "2021-07-01", 0.6),
        item("new", 2023, "2023-07-01", 0.6),
    ]

    best = select_best_acquisition(group_naip_acquisitions(infos))

    assert best["date"] == "2023-07-01"
