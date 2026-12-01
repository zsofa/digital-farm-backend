import json
from unittest.mock import MagicMock, Mock

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box, mapping

from services import parcel_spatial_service as service


PARCEL_ID = 34


@pytest.fixture
def database(monkeypatch):
    connection = MagicMock()
    cursor = connection.cursor.return_value.__enter__.return_value
    monkeypatch.setattr(service, "get_connection", lambda: connection)
    return connection, cursor


@pytest.fixture
def parcel_geometry():
    return box(19.0, 47.0, 19.01, 47.01)


def test_load_parcel_geometry_converts_database_wkt_to_a_polygon(database, parcel_geometry):
    connection, cursor = database
    cursor.fetchone.return_value = (parcel_geometry.wkt,)

    geometry = service.load_parcel_geometry(PARCEL_ID)

    assert geometry.equals(parcel_geometry)
    assert cursor.execute.call_args.args[1] == (PARCEL_ID,)
    connection.close.assert_called_once_with()


def test_missing_parcel_raises_after_closing_the_connection(database):
    connection, cursor = database
    cursor.fetchone.return_value = None

    with pytest.raises(ValueError, match=r"^Parcel not found: 34$"):
        service.load_parcel_geometry(PARCEL_ID)

    connection.close.assert_called_once_with()


def test_projection_preserves_the_parcel_location_and_boundary(parcel_geometry):
    projected = service.transform_to_soilgrids_crs(parcel_geometry)

    restored = gpd.GeoSeries([projected], crs=service.SOILGRIDS_CRS).to_crs("EPSG:4326").iloc[0]

    assert projected.is_valid
    assert projected.area > 100_000
    assert restored.equals_exact(parcel_geometry, tolerance=1e-7)


@pytest.mark.parametrize(
    ("pixels", "expected"),
    [
        ([[10, 30, 900], [20, -9999, 900]], 20.0),
        ([[-9999, -9999, 900], [-9999, -9999, 900]], None),
    ],
    ids=["exclude-nodata-and-outside-pixels", "no-valid-pixels-inside-parcel"],
)
def test_raster_mean_uses_only_valid_pixels_inside_the_parcel(tmp_path, pixels, expected):
    path = tmp_path / "soil.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=2,
        width=3,
        count=1,
        dtype="int16",
        transform=from_origin(0, 2, 1, 1),
        nodata=-9999,
    ) as raster:
        raster.write(np.asarray(pixels, dtype="int16"), 1)

    geometry = box(0.1, 0.1, 1.9, 1.9)

    if expected is None:
        with pytest.raises(ValueError, match=r"^No valid SoilGrids values found in soil\.tif\.$"):
            service.calculate_raster_mean(path, geometry)
    else:
        assert service.calculate_raster_mean(path, geometry) == pytest.approx(expected)


def test_missing_raster_error_identifies_the_file(tmp_path, parcel_geometry):
    path = tmp_path / "missing.tif"

    with pytest.raises(FileNotFoundError) as error:
        service.calculate_raster_mean(path, parcel_geometry)

    assert str(error.value) == f"Missing SoilGrids file: {path}"


def test_parcel_soil_uses_projected_geometry_depth_weights_and_unit_conversion(
    database, monkeypatch, parcel_geometry
):
    _, cursor = database
    cursor.fetchone.return_value = (parcel_geometry.wkt,)
    projected = service.transform_to_soilgrids_crs(parcel_geometry)
    layer_values = {
        "phh2o": {"0-5cm": 61, "5-15cm": 66, "15-30cm": 72},
        "soc": {"0-5cm": 300, "5-15cm": 240, "15-30cm": 120},
        "clay": {"0-5cm": 200, "5-15cm": 260, "15-30cm": 320},
    }
    values_by_file = {
        f"{name}_{depth}_mean.tif": value
        for name, layers in layer_values.items()
        for depth, value in layers.items()
    }

    def sample(path, geometry):
        assert geometry.equals_exact(projected, tolerance=0.001)
        return values_by_file[path.name]

    monkeypatch.setattr(service, "calculate_raster_mean", sample)

    assert service.calculate_parcel_soil(PARCEL_ID) == {
        "soil_ph": 6.82,
        "soil_soc_g_kg": 19.0,
        "soil_clay_pct": 28.0,
    }


def test_resolve_parcel_county_uses_the_requested_parcel_id(database):
    connection, cursor = database
    cursor.fetchone.return_value = ("Pest",)

    assert service.resolve_parcel_county(PARCEL_ID) == "Pest"

    assert cursor.execute.call_args.args[1] == (PARCEL_ID,)
    connection.close.assert_called_once_with()


def test_resolve_geojson_county_passes_the_polygon_as_a_bound_parameter(database, parcel_geometry):
    connection, cursor = database
    geometry = json.loads(json.dumps(mapping(parcel_geometry)))
    cursor.fetchone.return_value = ("Pest",)

    assert service.resolve_geojson_county(geometry) == "Pest"

    query, parameters = cursor.execute.call_args.args
    assert "ST_GeomFromGeoJSON(%s)" in query
    assert len(parameters) == 1
    assert json.loads(parameters[0]) == geometry
    connection.close.assert_called_once_with()


@pytest.mark.parametrize("lookup", ["stored-parcel", "submitted-boundary"])
def test_unresolved_county_reports_the_lookup_failure(database, parcel_geometry, lookup):
    connection, cursor = database
    cursor.fetchone.return_value = None

    with pytest.raises(ValueError) as error:
        if lookup == "stored-parcel":
            service.resolve_parcel_county(PARCEL_ID)
        else:
            service.resolve_geojson_county(mapping(parcel_geometry))

    expected = (
        "County could not be resolved for parcel 34."
        if lookup == "stored-parcel"
        else "The parcel must be located within a supported Hungarian county."
    )
    assert str(error.value) == expected
    connection.close.assert_called_once_with()


def test_generate_replaces_only_the_soilgrids_measurement_and_returns_the_saved_values(
    database, monkeypatch
):
    connection, cursor = database
    soil = {"soil_ph": 6.8, "soil_soc_g_kg": 19.0, "soil_clay_pct": 28.0}
    calculate = Mock(return_value=soil)
    monkeypatch.setattr(service, "calculate_parcel_soil", calculate)

    assert service.generate_parcel_soil(PARCEL_ID) == soil

    calculate.assert_called_once_with(PARCEL_ID)
    delete, insert = cursor.execute.call_args_list
    delete_sql, delete_params = delete.args
    insert_sql, insert_params = insert.args

    assert "DELETE FROM app.parcel_soil" in delete_sql
    assert "source = 'soilgrids'" in delete_sql
    assert delete_params == (PARCEL_ID,)
    assert "INSERT INTO app.parcel_soil" in insert_sql
    assert "'soilgrids'" in insert_sql
    assert insert_params == (PARCEL_ID, 6.8, 19.0, 28.0)
    connection.commit.assert_called_once_with()
    connection.rollback.assert_not_called()
    connection.close.assert_called_once_with()


def test_failed_replacement_rolls_back_the_deletion(database):
    connection, cursor = database
    cursor.execute.side_effect = [None, RuntimeError("Insert failed")]
    soil = {"soil_ph": 6.8, "soil_soc_g_kg": 19.0, "soil_clay_pct": 28.0}

    with pytest.raises(RuntimeError, match="Insert failed"):
        service.save_soilgrids_result(PARCEL_ID, soil)

    connection.commit.assert_not_called()
    connection.rollback.assert_called_once_with()
    connection.close.assert_called_once_with()