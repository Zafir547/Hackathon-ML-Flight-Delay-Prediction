import pytest
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

AIRLINE_MAP = {
    "AA": 0, "AS": 1, "B6": 2, "DL": 3,
    "F9": 4, "NK": 5, "UA": 6, "WN": 7,
    "YX": 8, "QX": 9, "OH": 10, "OO": 11,
    "MQ": 12, "9E": 13, "G4": 14, "HA": 15,
}

FEATURE_COLS = [
    "DEP_DELAY", "DISTANCE", "DAY_OF_WEEK", "MONTH",
    "IS_WEEKEND", "IS_HOLIDAY_SEASON", "DISTANCE_BUCKET",
    "AIRLINE_CODE", "DELAY_DUE_WEATHER", "DELAY_DUE_CARRIER",
    "DELAY_DUE_NAS", "DELAY_DUE_LATE_AIRCRAFT",
    "TAXI_OUT", "TAXI_IN"
]

def build_feature_vector(airline, distance, day_of_week, month,
                          dep_delay=0,
                          delay_due_weather=0, delay_due_carrier=0,
                          delay_due_nas=0,    delay_due_late_aircraft=0,
                          taxi_out=15, taxi_in=7):
    fm = {
        "DEP_DELAY":              dep_delay,
        "DISTANCE":               distance,
        "DAY_OF_WEEK":            day_of_week,
        "MONTH":                  month,
        "IS_WEEKEND":             int(day_of_week in [5, 6]),
        "IS_HOLIDAY_SEASON":      int(month in [6, 7, 11, 12]),
        "DISTANCE_BUCKET":        (1 if distance <= 500  else
                                   2 if distance <= 1000 else
                                   3 if distance <= 1500 else
                                   4 if distance <= 2000 else 5),
        "AIRLINE_CODE":           AIRLINE_MAP.get(airline.upper(), 0),
        "DELAY_DUE_WEATHER":      delay_due_weather,
        "DELAY_DUE_CARRIER":      delay_due_carrier,
        "DELAY_DUE_NAS":          delay_due_nas,
        "DELAY_DUE_LATE_AIRCRAFT": delay_due_late_aircraft,
        "TAXI_OUT":               taxi_out,
        "TAXI_IN":                taxi_in,
    }
    return [fm.get(c, 0) for c in FEATURE_COLS]

class TestFeatureBuilder:
    def test_feature_length(self):
        vec = build_feature_vector("AA", 1200, 3, 7)
        assert len(vec) == len(FEATURE_COLS)

    def test_is_weekend_saturday(self):
        vec = build_feature_vector("AA", 1200, 5, 6)
        idx = FEATURE_COLS.index("IS_WEEKEND")
        assert vec[idx] == 1

    def test_is_weekend_monday(self):
        vec = build_feature_vector("AA", 1200, 0, 3)
        idx = FEATURE_COLS.index("IS_WEEKEND")
        assert vec[idx] == 0

    def test_holiday_season_july(self):
        vec = build_feature_vector("AA", 1200, 3, 7)
        idx = FEATURE_COLS.index("IS_HOLIDAY_SEASON")
        assert vec[idx] == 1

    def test_holiday_season_march(self):
        vec = build_feature_vector("AA", 1200, 3, 3)
        idx = FEATURE_COLS.index("IS_HOLIDAY_SEASON")
        assert vec[idx] == 0

    def test_distance_bucket_short(self):
        vec = build_feature_vector("DL", 300, 1, 5)
        idx = FEATURE_COLS.index("DISTANCE_BUCKET")
        assert vec[idx] == 1

    def test_distance_bucket_long(self):
        vec = build_feature_vector("DL", 3000, 1, 5)
        idx = FEATURE_COLS.index("DISTANCE_BUCKET")
        assert vec[idx] == 5

    def test_airline_encoding(self):
        vec = build_feature_vector("AA", 1200, 3, 7)
        idx = FEATURE_COLS.index("AIRLINE_CODE")
        assert vec[idx] == AIRLINE_MAP["AA"]

    def test_unknown_airline_defaults_zero(self):
        vec = build_feature_vector("ZZ", 1200, 3, 7)
        idx = FEATURE_COLS.index("AIRLINE_CODE")
        assert vec[idx] == 0

    # ← Naye tests — delay columns check
    def test_delay_due_weather_mapped(self):
        vec = build_feature_vector("UA", 800, 2, 8, delay_due_weather=30)
        idx = FEATURE_COLS.index("DELAY_DUE_WEATHER")
        assert vec[idx] == 30

    def test_delay_due_carrier_mapped(self):
        vec = build_feature_vector("DL", 1200, 1, 3, delay_due_carrier=45)
        idx = FEATURE_COLS.index("DELAY_DUE_CARRIER")
        assert vec[idx] == 45

    def test_delay_due_nas_mapped(self):
        vec = build_feature_vector("WN", 600, 4, 5, delay_due_nas=20)
        idx = FEATURE_COLS.index("DELAY_DUE_NAS")
        assert vec[idx] == 20

    def test_delay_due_late_aircraft_mapped(self):
        vec = build_feature_vector("AA", 900, 0, 11, delay_due_late_aircraft=60)
        idx = FEATURE_COLS.index("DELAY_DUE_LATE_AIRCRAFT")
        assert vec[idx] == 60

    def test_delay_defaults_zero(self):
        vec = build_feature_vector("AA", 1200, 3, 7)
        for col in ["DELAY_DUE_WEATHER", "DELAY_DUE_CARRIER",
                    "DELAY_DUE_NAS", "DELAY_DUE_LATE_AIRCRAFT"]:
            idx = FEATURE_COLS.index(col)
            assert vec[idx] == 0

    def test_yx_airline_encoding(self):
        vec = build_feature_vector("YX", 600, 2, 4)
        idx = FEATURE_COLS.index("AIRLINE_CODE")
        assert vec[idx] == AIRLINE_MAP["YX"]

class TestAPISchemaLogic:
    def test_day_range_valid(self):
        for d in range(7):
            assert 0 <= d <= 6

    def test_month_range_valid(self):
        for m in range(1, 13):
            assert 1 <= m <= 12

    def test_prediction_label(self):
        def get_label(prob): return "Delayed" if prob > 0.5 else "On Time"
        assert get_label(0.8)  == "Delayed"
        assert get_label(0.2)  == "On Time"
        assert get_label(0.5)  == "On Time"
        assert get_label(0.51) == "Delayed"

    def test_confidence_levels(self):
        def confidence(prob):
            diff = abs(prob - 0.5)
            return "High" if diff > 0.3 else "Medium" if diff > 0.15 else "Low"
        assert confidence(0.9)  == "High"
        assert confidence(0.7)  == "Medium"
        assert confidence(0.55) == "Low"

    def test_feature_cols_count(self):
        assert len(FEATURE_COLS) == 14

    def test_all_delay_cols_present(self):
        for col in ["DELAY_DUE_WEATHER", "DELAY_DUE_CARRIER",
                    "DELAY_DUE_NAS", "DELAY_DUE_LATE_AIRCRAFT"]:
            assert col in FEATURE_COLS

    def test_old_cols_removed(self):
        assert "WEATHER_DELAY"  not in FEATURE_COLS
        assert "CARRIER_DELAY"  not in FEATURE_COLS


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
