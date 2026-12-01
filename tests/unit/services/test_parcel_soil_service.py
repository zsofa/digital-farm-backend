from datetime import date, datetime, timezone
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from services import parcel_soil_service as service


PARCEL_ID = 34
MEASURED_AT = date(2026, 4, 1)
CREATED_AT = datetime(2026, 4, 2, 8, 0, tzinfo=timezone.utc)
SOIL = {"soil_ph": 7.0, "soil_soc_g_kg": 20.0, "soil_clay_pct": 30.0}


@pytest.fixture
def database(monkeypatch):
    connection = MagicMock()
    cursor = connection.cursor.return_value.__enter__.return_value
    monkeypatch.setattr(service, "get_connection", lambda: connection)
    return connection, cursor


@pytest.mark.parametrize(
    ("raw_date", "expected"),
    [
        ("2026-04-01", MEASURED_AT),
        (MEASURED_AT, MEASURED_AT),
        ("", None),
        (None, None),
    ],
)
def test_normalizes_numeric_strings_and_optional_measurement_date(raw_date, expected):
    result = service.validate_user_soil_data({
        "soil_ph": "7.0",
        "soil_soc_g_kg": "20",
        "soil_clay_pct": "30",
        "measured_at": raw_date,
    })

    assert result == {**SOIL, "measured_at": expected}


@pytest.mark.parametrize("field", SOIL)
def test_requires_each_soil_measurement(field):
    data = SOIL.copy()
    del data[field]

    with pytest.raises(ValueError) as error:
        service.validate_user_soil_data(data)

    assert str(error.value) == f"{field} is required."


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("soil_ph", "unknown", "Soil values must be numeric."),
        ("soil_ph", 14.1, "Soil pH must be between 0 and 14."),
        ("soil_soc_g_kg", -1, "Soil organic carbon cannot be negative."),
        ("soil_clay_pct", 101, "Clay content must be between 0 and 100%."),
        ("measured_at", "2026-02-30", "Measurement date must use YYYY-MM-DD format."),
    ],
)
def test_rejects_invalid_measurements(field, value, message):
    with pytest.raises(ValueError) as error:
        service.validate_user_soil_data({**SOIL, field: value})

    assert str(error.value) == message


@pytest.mark.parametrize("carbon", [17.0, 23.0])
def test_accepts_both_exact_fifteen_percent_limits(monkeypatch, carbon):
    monkeypatch.setattr(service, "get_soilgrids_reference", lambda _: SOIL)

    service.validate_soilgrids_deviation(PARCEL_ID, {**SOIL, "soil_soc_g_kg": carbon})


def test_reports_each_measurement_outside_the_reference_range(monkeypatch):
    monkeypatch.setattr(service, "get_soilgrids_reference", lambda _: SOIL)

    with pytest.raises(ValueError) as error:
        service.validate_soilgrids_deviation(
            PARCEL_ID,
            {**SOIL, "soil_soc_g_kg": 23.001, "soil_clay_pct": 25.499},
        )

    assert str(error.value) == (
        "Soil organic carbon cannot differ from the SoilGrids value by more than 15%. "
        "Clay content cannot differ from the SoilGrids value by more than 15%."
    )


def test_zero_reference_accepts_only_zero(monkeypatch):
    reference = {**SOIL, "soil_soc_g_kg": 0}
    monkeypatch.setattr(service, "get_soilgrids_reference", lambda _: reference)

    service.validate_soilgrids_deviation(PARCEL_ID, reference)

    with pytest.raises(ValueError, match="Soil organic carbon cannot differ"):
        service.validate_soilgrids_deviation(
            PARCEL_ID, {**reference, "soil_soc_g_kg": 0.001}
        )


def test_missing_reference_prevents_a_measurement_write(monkeypatch):
    monkeypatch.setattr(service, "resolve_parcel_soil", lambda _: None)
    monkeypatch.setattr(service, "get_soilgrids_reference", lambda _: None)
    connect = Mock()
    monkeypatch.setattr(service, "get_connection", connect)

    with pytest.raises(ValueError, match="SoilGrids reference data is unavailable"):
        service.save_user_soil(PARCEL_ID, SOIL)

    connect.assert_not_called()


@pytest.mark.parametrize(
    ("pixels", "expected"),
    [
        ([[10, -9999], [30, float("nan")]], 20.0),
        ([[-9999, -9999], [-9999, -9999]], None),
    ],
    ids=["ignore-nodata-and-nan", "no-valid-pixels"],
)
def test_raster_mean_uses_only_valid_pixels(tmp_path, pixels, expected):
    path = tmp_path / "soil.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=2,
        width=2,
        count=1,
        dtype="float32",
        transform=from_origin(0, 2, 1, 1),
        nodata=-9999,
    ) as raster:
        raster.write(np.array(pixels, dtype="float32"), 1)

    geometry = box(0, 0, 2, 2)

    if expected is None:
        with pytest.raises(ValueError, match=r"No SoilGrids pixels found in soil\.tif"):
            service.calculate_raster_mean(path, geometry)
    else:
        assert service.calculate_raster_mean(path, geometry) == pytest.approx(expected)


def test_calculation_weights_layers_by_depth_and_converts_soilgrids_units(monkeypatch):
    geometry = box(19, 47, 19.01, 47.01)
    projected = service.transform_geometry_to_soilgrids(geometry)
    monkeypatch.setattr(service, "load_parcel_geometry", lambda _: geometry)

    values = {
        **dict(zip(service.PH_FILES, [60, 66, 72])),
        **dict(zip(service.SOC_FILES, [300, 240, 120])),
        **dict(zip(service.CLAY_FILES, [200, 260, 320])),
    }

    def raster_mean(path, sampled_geometry):
        assert sampled_geometry.equals_exact(projected, 0.001)
        return values[path]

    monkeypatch.setattr(service, "calculate_raster_mean", raster_mean)

    assert service.calculate_parcel_soil(PARCEL_ID) == {
        "soil_ph": 6.8,
        "soil_soc_g_kg": 19.0,
        "soil_clay_pct": 28.0,
    }


def test_existing_measurement_is_returned_without_generating_raster_data(database, monkeypatch):
    connection, cursor = database
    cursor.fetchone.return_value = ("user", 7, 20, 30, MEASURED_AT)
    generate = Mock()
    monkeypatch.setattr(service, "generate_parcel_soil", generate)

    assert service.resolve_parcel_soil(PARCEL_ID) == {
        **SOIL,
        "source": "user",
        "measured_at": "2026-04-01",
    }
    generate.assert_not_called()
    connection.close.assert_called_once_with()


@pytest.mark.parametrize("available", [True, False], ids=["generated", "unavailable"])
def test_missing_stored_soil_triggers_generation(database, monkeypatch, available):
    _, cursor = database
    cursor.fetchone.return_value = None
    generate = Mock(return_value=SOIL) if available else Mock(side_effect=ValueError("No pixels"))
    monkeypatch.setattr(service, "generate_parcel_soil", generate)

    result = service.resolve_parcel_soil(PARCEL_ID)

    generate.assert_called_once_with(PARCEL_ID)
    assert result == ({**SOIL, "source": "soilgrids", "measured_at": None} if available else None)


@pytest.mark.parametrize(
    ("existing_id", "previous", "revision_changes"),
    [
        (None, {**SOIL, "source": "soilgrids"}, True),
        (91, {**SOIL, "source": "user", "soil_ph": 6.8}, True),
        (91, {**SOIL, "source": "user", "measured_at": "2026-03-01"}, False),
    ],
    ids=["first-user-measurement", "changed-soil-value", "date-only-change"],
)
def test_save_inserts_or_updates_and_revises_only_for_changed_soil_inputs(
    database, monkeypatch, existing_id, previous, revision_changes
):
    connection, cursor = database
    monkeypatch.setattr(service, "resolve_parcel_soil", lambda _: previous)
    monkeypatch.setattr(service, "get_soilgrids_reference", lambda _: SOIL)
    saved_row = (91, PARCEL_ID, "user", 7, 20, 30, MEASURED_AT, CREATED_AT)
    cursor.fetchone.side_effect = [None if existing_id is None else (existing_id,), saved_row]

    result = service.save_user_soil(PARCEL_ID, {**SOIL, "measured_at": "2026-04-01"})

    statements = [
        (" ".join(sql.split()), params)
        for (sql, params), _ in cursor.execute.call_args_list
    ]
    write_sql, write_params = statements[1]
    if existing_id is None:
        assert write_sql.startswith("INSERT INTO app.parcel_soil")
        assert write_params == (PARCEL_ID, 7.0, 20.0, 30.0, MEASURED_AT)
    else:
        assert write_sql.startswith("UPDATE app.parcel_soil")
        assert write_params == (7.0, 20.0, 30.0, MEASURED_AT, existing_id)

    cleanup_sql, cleanup_params = statements[2]
    assert "source = 'user'" in cleanup_sql
    assert "id <> %s" in cleanup_sql
    assert cleanup_params == (PARCEL_ID, 91)

    revisions = [params for sql, params in statements if "revision + 1" in sql]
    assert revisions == ([(PARCEL_ID,)] if revision_changes else [])
    assert result == {
        **SOIL,
        "id": 91,
        "parcel_id": PARCEL_ID,
        "source": "user",
        "measured_at": "2026-04-01",
        "created_at": CREATED_AT.isoformat(),
    }
    connection.commit.assert_called_once_with()
    connection.close.assert_called_once_with()


@pytest.mark.parametrize("deleted_count", [0, 1, 2])
def test_removal_increments_revision_once_only_if_user_rows_were_deleted(database, deleted_count):
    connection, cursor = database
    cursor.rowcount = deleted_count

    assert service.delete_user_soil(PARCEL_ID) is (deleted_count > 0)

    statements = [" ".join(call.args[0].split()) for call in cursor.execute.call_args_list]
    assert statements[0].startswith("DELETE FROM app.parcel_soil")
    assert "source = 'user'" in statements[0]
    assert sum("revision + 1" in sql for sql in statements) == int(deleted_count > 0)
    connection.commit.assert_called_once_with()
    connection.close.assert_called_once_with()


def test_failed_soilgrids_replacement_rolls_back_the_deletion(database):
    connection, cursor = database
    cursor.execute.side_effect = [None, RuntimeError("Insert failed")]

    with pytest.raises(RuntimeError, match="Insert failed"):
        service.save_soilgrids_result(PARCEL_ID, SOIL)

    connection.commit.assert_not_called()
    connection.rollback.assert_called_once_with()
    connection.close.assert_called_once_with()