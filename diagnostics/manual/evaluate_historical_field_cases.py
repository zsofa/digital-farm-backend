import argparse
import csv
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


BACKEND_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND_ROOT))

from db.connection import get_connection
from ml.scenarios.features import SCENARIO_FEATURE_COLUMNS
from ml.scenarios.scenario_service import (
    MODEL_FILE,
    calculate_recent_yield,
    get_model_artifact,
    simulate_yield_scenarios,
)
from services.parcel_soil_service import resolve_parcel_soil
from services.parcel_spatial_service import resolve_parcel_county


CASES = [
    {
        "case_id": "tabajd_wheat_2017",
        "location": "Tabajd",
        "expected_county": "Fejér",
        "crop": "wheat",
        "harvest_year": 2017,
        "reported_yield_t_ha": 6.80,
        "reported_field_area_ha": 7.0,
        "source_url": (
            "https://agroforum.hu/hazikert-2/haz-taj-blog/"
            "egy-csoda-amit-csinalsz-erno-dehogy-kenyeret-az-asztalra-"
            "nyari-betakaritasi-beszamolo-2017/"
        ),
    },
    {
        "case_id": "tabajd_barley_2017",
        "location": "Tabajd",
        "expected_county": "Fejér",
        "crop": "barley",
        "harvest_year": 2017,
        "reported_yield_t_ha": 5.50,
        "reported_field_area_ha": 25.0,
        "source_url": (
            "https://agroforum.hu/hazikert-2/haz-taj-blog/"
            "egy-csoda-amit-csinalsz-erno-dehogy-kenyeret-az-asztalra-"
            "nyari-betakaritasi-beszamolo-2017/"
        ),
    },
    {
        "case_id": "regoly_maize_2022_22-2-22",
        "location": "Regöly",
        "expected_county": "Tolna",
        "crop": "maize",
        "harvest_year": 2022,
        "reported_yield_t_ha": 5.89,
        "reported_field_area_ha": None,
        "source_url": (
            "https://www.magyarkukoricaklub.hu/data/file/"
            "2022/12/13/tajekoztato-a-xiv_ktv.pdf?show="
        ),
    },
]

SOIL_LIMITS = {
    "soil_ph": (0.0, 14.0),
    "soil_soc_g_kg": (0.0, 1000.0),
    "soil_clay_pct": (0.0, 100.0),
}


def fetch_one(query, parameters):
    connection = get_connection()

    try:
        with connection.cursor() as cursor:
            cursor.execute(query, parameters)
            return cursor.fetchone()
    finally:
        connection.close()


def load_parcel(parcel_id):
    row = fetch_one(
        """
        SELECT name, official_area_ha
        FROM app.parcel
        WHERE id = %s;
        """,
        (parcel_id,),
    )

    if row is None:
        raise ValueError(f"Parcel {parcel_id} does not exist.")

    if row[1] is None:
        raise ValueError(f"Parcel {parcel_id} has no official area.")

    area = float(row[1])

    if not math.isfinite(area) or area <= 0:
        raise ValueError(
            f"Parcel {parcel_id} must have a positive finite area."
        )

    return {
        "id": parcel_id,
        "name": row[0],
        "official_area_ha": area,
        "county_name": resolve_parcel_county(parcel_id),
    }


def load_active_soil(parcel_id):
    resolved = resolve_parcel_soil(parcel_id)

    if resolved is None:
        raise ValueError(f"No soil data available for parcel {parcel_id}.")

    values = {}

    for name, (minimum, maximum) in SOIL_LIMITS.items():
        raw_value = resolved.get(name)

        if raw_value is None:
            raise ValueError(
                f"Missing {name} for parcel {parcel_id}."
            )

        value = float(raw_value)

        if not math.isfinite(value) or not minimum <= value <= maximum:
            raise ValueError(
                f"Invalid {name} for parcel {parcel_id}: {value}."
            )

        values[name] = value

    return {
        "source": resolved["source"],
        "measured_at": resolved.get("measured_at"),
        **values,
    }


def load_actual_weather(county_name, crop, season_start_year):
    row = fetch_one(
        """
        SELECT
            season_mean_temperature_c,
            season_precipitation_mm
        FROM processed.weather_seasonal
        WHERE county_name = %s
          AND crop = %s
          AND season_start_year = %s;
        """,
        (county_name, crop, season_start_year),
    )

    if row is None or any(value is None for value in row):
        raise ValueError(
            "Missing actual seasonal weather for "
            f"{county_name}, {crop}, season {season_start_year}."
        )

    temperature, precipitation = map(float, row)

    if not math.isfinite(temperature):
        raise ValueError("Seasonal temperature must be finite.")

    if not math.isfinite(precipitation) or precipitation < 0:
        raise ValueError(
            "Seasonal precipitation must be finite and non-negative."
        )

    return {
        "temperature_c": temperature,
        "precipitation_mm": precipitation,
    }


def build_result(
    scenario_name,
    weather,
    predicted_yield,
    reported_yield,
    area,
):
    predicted_yield = float(predicted_yield)

    if not math.isfinite(predicted_yield) or predicted_yield < 0:
        raise ValueError(
            f"Invalid prediction for {scenario_name}: {predicted_yield}."
        )

    difference = predicted_yield - reported_yield

    return {
        "scenario": scenario_name,
        "temperature_c": float(weather["temperature_c"]),
        "precipitation_mm": float(weather["precipitation_mm"]),
        "predicted_yield_t_ha": predicted_yield,
        "estimated_total_t": predicted_yield * area,
        "reported_yield_t_ha": reported_yield,
        "difference_t_ha": difference,
        "absolute_difference_t_ha": abs(difference),
        "difference_pct": difference / reported_yield * 100.0,
    }


def evaluate_case(case, parcel_id, artifact):
    parcel = load_parcel(parcel_id)

    if parcel["county_name"] != case["expected_county"]:
        raise ValueError(
            f"Case {case['case_id']} requires a parcel in "
            f"{case['expected_county']}, but parcel {parcel_id} "
            f"is in {parcel['county_name']}."
        )

    active_soil = load_active_soil(parcel_id)
    soil_features = {
        name: active_soil[name]
        for name in SOIL_LIMITS
    }

    crop = case["crop"]
    season_start_year = (
        case["harvest_year"]
        if crop == "maize"
        else case["harvest_year"] - 1
    )

    recent_yield, recent_years = calculate_recent_yield(
        county_name=parcel["county_name"],
        crop=crop,
        target_season_start_year=season_start_year,
    )

    if not math.isfinite(recent_yield) or recent_yield < 0:
        raise ValueError("Invalid historical mean yield.")

    actual_weather = load_actual_weather(
        parcel["county_name"],
        crop,
        season_start_year,
    )

    actual_features = {
        "crop": crop,
        **soil_features,
        "season_temperature_c": actual_weather["temperature_c"],
        "season_precipitation_mm": actual_weather["precipitation_mm"],
        "recent_yield_mean_t_ha": recent_yield,
    }

    dataframe = pd.DataFrame(
        [actual_features],
        columns=SCENARIO_FEATURE_COLUMNS,
    )

    actual_prediction = artifact["model"].predict(dataframe)[0]

    results = [
        build_result(
            scenario_name="actual_weather",
            weather=actual_weather,
            predicted_yield=actual_prediction,
            reported_yield=case["reported_yield_t_ha"],
            area=parcel["official_area_ha"],
        )
    ]

    application_output = simulate_yield_scenarios(
        county_name=parcel["county_name"],
        crop=crop,
        target_season_start_year=season_start_year,
        soil=soil_features,
        area_ha=parcel["official_area_ha"],
    )

    for scenario_name in ("dry_hot", "expected", "wet_cool"):
        scenario = application_output["scenarios"][scenario_name]

        results.append(
            build_result(
                scenario_name=scenario_name,
                weather=scenario,
                predicted_yield=scenario["predicted_yield_t_ha"],
                reported_yield=case["reported_yield_t_ha"],
                area=parcel["official_area_ha"],
            )
        )

    return {
        **case,
        "season_start_year": season_start_year,
        "parcel": parcel,
        "active_soil": active_soil,
        "recent_yield_mean_t_ha": recent_yield,
        "recent_yield_years": recent_years,
        "actual_weather_model_inputs": actual_features,
        "results": results,
        "application_scenario_output": application_output,
    }


def save_report(report, output_directory):
    output_directory.mkdir(parents=True, exist_ok=False)

    json_file = output_directory / "report.json"

    with json_file.open("w", encoding="utf-8") as output:
        json.dump(
            report,
            output,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )

    rows = []

    for case in report["cases"]:
        for result in case["results"]:
            rows.append({
                "case_id": case["case_id"],
                "location": case["location"],
                "crop": case["crop"],
                "harvest_year": case["harvest_year"],
                "season_start_year": case["season_start_year"],
                "parcel_id": case["parcel"]["id"],
                "parcel_name": case["parcel"]["name"],
                "county_name": case["parcel"]["county_name"],
                "official_area_ha": case["parcel"]["official_area_ha"],
                "reported_field_area_ha": case["reported_field_area_ha"],
                "soil_source": case["active_soil"]["source"],
                "soil_measured_at": case["active_soil"]["measured_at"],
                **{
                    name: case["active_soil"][name]
                    for name in SOIL_LIMITS
                },
                "recent_yield_mean_t_ha": case["recent_yield_mean_t_ha"],
                "recent_yield_years": ",".join(
                    map(str, case["recent_yield_years"])
                ),
                **result,
                "source_url": case["source_url"],
                "model_file": report["model"]["file"],
                "model_version": report["model"]["version"],
                "moisture_basis_status": "not_verified",
                "exact_source_parcel_match": "not_verified",
            })

    csv_file = output_directory / "results.csv"

    with csv_file.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=list(rows[0]),
            delimiter=";",
        )
        writer.writeheader()
        writer.writerows(rows)

    return json_file, csv_file


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate historical field cases using active parcel soil, "
            "actual seasonal weather and application weather scenarios."
        )
    )

    parser.add_argument("--wheat-parcel-id", type=int, required=True)
    parser.add_argument("--barley-parcel-id", type=int, required=True)
    parser.add_argument("--maize-parcel-id", type=int, required=True)

    return parser.parse_args()


def main():
    arguments = parse_arguments()

    parcel_ids = {
        "wheat": arguments.wheat_parcel_id,
        "barley": arguments.barley_parcel_id,
        "maize": arguments.maize_parcel_id,
    }

    if any(parcel_id <= 0 for parcel_id in parcel_ids.values()):
        raise ValueError("Parcel IDs must be positive integers.")

    artifact = get_model_artifact()
    timestamp = datetime.now(timezone.utc)

    report = {
        "created_at_utc": timestamp.isoformat(),
        "evaluation_type": "exploratory_historical_field_comparison",
        "model": {
            "file": str(MODEL_FILE),
            "version": artifact.get("version"),
            "variant": artifact.get("model_variant"),
            "training_year_min": artifact.get("training_year_min"),
            "training_year_max": artifact.get("training_year_max"),
        },
        "limitations": [
            "Exact correspondence to the published fields is not verified.",
            "Active parcel soil may not represent historical soil conditions.",
            "Weather and historical yield inputs are county-level data.",
            "Reported and predicted yield moisture bases are not verified.",
            "Temporal independence from model training is not guaranteed.",
            "Scenario differences are exploratory comparisons.",
            "Total production uses the selected application's parcel area.",
            "Application scenario predictions may already be rounded.",
        ],
        "cases": [],
    }

    for case in CASES:
        print(f"\nEvaluating {case['case_id']}...")

        evaluated = evaluate_case(
            case,
            parcel_ids[case["crop"]],
            artifact,
        )
        report["cases"].append(evaluated)

        print(json.dumps(
            evaluated,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ))

    output_directory = (
        BACKEND_ROOT
        / "diagnostics"
        / "results"
        / "historical_field_cases"
        / timestamp.strftime("%Y%m%dT%H%M%S%fZ")
    )

    json_file, csv_file = save_report(report, output_directory)

    print("\nEvaluation completed.")
    print(f"Full report: {json_file}")
    print(f"CSV results: {csv_file}")
    print(
        "\nInterpret differences as provisional until the yield "
        "moisture basis and source parcel correspondence are verified."
    )


if __name__ == "__main__":
    main()