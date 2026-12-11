import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import app
import predict_helper
from soil_profiles import CROP_SOIL_PROFILES, get_soil_profile


class TestCropYieldApp(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        app.app.testing = True
        cls.client = app.app.test_client()

    def test_predict_helper(self):
        """Test standalone predict_helper function across multiple crops."""
        # 2018 Rice
        pred_rice = predict_helper.predict_yield("Andhra Pradesh", "Rice", "Kharif", 2018, 5.0)
        self.assertIsInstance(pred_rice, float)
        self.assertGreater(pred_rice, 0.0)
        print(f"\n[Test] Standalone predict_helper (Rice): {pred_rice:.3f} tonnes/ha")

        # Sugarcane
        pred_sugar = predict_helper.predict_yield("Uttar Pradesh", "Sugarcane", "Whole Year", 2018, 5.0)
        self.assertIsInstance(pred_sugar, float)
        self.assertGreater(pred_sugar, 30.0)
        print(f"[Test] Standalone predict_helper (Sugarcane): {pred_sugar:.3f} tonnes/ha")

        # Cotton
        pred_cotton = predict_helper.predict_yield("Gujarat", "Cotton", "Kharif", 2018, 5.0)
        self.assertIsInstance(pred_cotton, float)
        self.assertGreater(pred_cotton, 0.0)
        self.assertLess(pred_cotton, 5.0)
        print(f"[Test] Standalone predict_helper (Cotton): {pred_cotton:.3f} tonnes/ha")

        # 2025 has no historical weather, checks automated imputation
        pred_imputed = predict_helper.predict_yield("Punjab", "Wheat", "Rabi", 2025, 10.0)
        self.assertIsInstance(pred_imputed, float)
        self.assertGreater(pred_imputed, 0.0)
        print(f"[Test] Standalone predict_helper (2025 imputed weather Wheat): {pred_imputed:.3f} tonnes/ha")

    def test_get_index(self):
        """Test GET route of the Flask application with all 37 crops."""
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        self.assertIn("Crop Yield Prediction", html)
        self.assertIn("weather lookup", html.lower())
        self.assertIn("Select state", html)
        self.assertIn("Select district", html)
        self.assertIn("Rice", html)
        self.assertIn("Wheat", html)
        self.assertIn("Cotton", html)
        self.assertIn("Sugarcane", html)
        print("[Test] GET / route rendered successfully with multi-crop options.")

    def test_post_prediction_with_weather(self):
        """Test POST route with historical year (weather matched)."""
        payload = {
            "state": "Andhra Pradesh",
            "district": "Chittoor",
            "crop": "Rice",
            "season": "Kharif",
            "year": "2018",
            "area": "5.0",
        }
        response = self.client.post("/", data=payload)
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        self.assertIn("Prediction results", html)
        self.assertIn("Automatic Weather Lookup Applied", html)
        self.assertIn("tonnes/hectare", html)
        self.assertIn("Estimated production", html)
        print("[Test] POST / with weather match succeeded.")

    def test_post_prediction_imputed_weather(self):
        """Test POST route with future year (weather imputed)."""
        payload = {
            "state": "Punjab",
            "district": "Amritsar",
            "crop": "Maize",
            "season": "Kharif",
            "year": "2025",
            "area": "2.5",
        }
        response = self.client.post("/", data=payload)
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        self.assertIn("Prediction results", html)
        self.assertIn("Automatic Weather Lookup (Imputed)", html)
        self.assertIn("Estimated production", html)
        print("[Test] POST / with imputed weather succeeded.")

    def test_post_sugarcane_prediction(self):
        """Test POST route predicting high-yield crop (Sugarcane)."""
        payload = {
            "state": "Uttar Pradesh",
            "district": "Meerut",
            "crop": "Sugarcane",
            "season": "Whole Year",
            "year": "2019",
            "area": "10.0",
        }
        response = self.client.post("/", data=payload)
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        self.assertIn("Prediction results", html)
        self.assertIn("Estimated production", html)
        print("[Test] POST / with Sugarcane succeeded.")

    def test_post_invalid_input(self):
        """Test POST route with invalid input (negative area)."""
        payload = {
            "state": "Punjab",
            "district": "Amritsar",
            "crop": "Rice",
            "season": "Kharif",
            "year": "2020",
            "area": "-5.0",
        }
        response = self.client.post("/", data=payload)
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        self.assertIn("Area must be greater than zero.", html)
        print("[Test] POST / with invalid area triggered validation error correctly.")

    def test_best_conditions_and_soil_coverage(self):
        """Test best-yield conditions optimizer and explicit soil profile coverage for all 37 crops."""
        for crop in app.META["crops"]:
            self.assertIn(crop, CROP_SOIL_PROFILES)
            profile = get_soil_profile(crop)
            self.assertIn("ph_range", profile)
            self.assertIn("nitrogen_kg_ha", profile)

        best = predict_helper.get_best_yield_conditions("Andhra Pradesh", "Rice", "Kharif", 2018, 4.0)
        self.assertGreaterEqual(best["optimal_yield"], best["current_yield"])
        self.assertIn("optimal_avg_max_c", best["temperature"])
        self.assertIn("optimal_annual_mm", best["rainfall"])
        self.assertIn("best_season", best["season"])
        self.assertIn("soil_type", best["soil"])
        print(
            f"[Test] Best Rice conditions: {best['optimal_yield']:.3f} t/ha at "
            f"{best['temperature']['optimal_avg_max_c']}°C max, "
            f"{best['rainfall']['optimal_annual_mm']} mm rain, pH {best['soil']['ph_range']}"
        )

    def test_what_if_helper_and_api(self):
        """Test Climate What-If simulation helper, HTML rendering, and /api/what-if endpoint."""
        baseline = predict_helper.simulate_climate_scenario(
            "Andhra Pradesh", "Rice", "Kharif", 2018, 4.0, delta_temp_c=0.0, delta_rain_pct=0.0
        )
        self.assertEqual(baseline["yield_delta"], 0.0)
        self.assertIn("model_comparison", baseline)

        shifted = predict_helper.simulate_climate_scenario(
            "Andhra Pradesh", "Rice", "Kharif", 2018, 4.0, delta_temp_c=2.5, delta_rain_pct=-25.0
        )
        self.assertAlmostEqual(
            shifted["simulated_weather"]["avg_max_temp"],
            round(baseline["baseline_weather"]["avg_max_temp"] + 2.5, 1),
            places=1,
        )

        # Verify POST / renders both new panels even on future year (2025)
        html_resp = self.client.post(
            "/",
            data={
                "state": "Andhra Pradesh",
                "district": "Dr. B.R. Ambedkar Konaseema",
                "crop": "Rice",
                "season": "Kharif",
                "year": "2025",
                "area": "4.0",
            },
        )
        self.assertEqual(html_resp.status_code, 200)
        html = html_resp.get_data(as_text=True)
        self.assertIn("Best Conditions for Maximum Yield", html)
        self.assertIn("Climate What-If Tool", html)
        self.assertIn("Optimal Soil Physical", html)

        # Verify /api/what-if JSON endpoint
        api_resp = self.client.post(
            "/api/what-if",
            json={
                "state": "Andhra Pradesh",
                "district": "Dr. B.R. Ambedkar Konaseema",
                "crop": "Rice",
                "season": "Kharif",
                "year": "2022",
                "area": "4.0",
                "delta_temp": 2.0,
                "delta_rain": -20.0,
            },
        )
        self.assertEqual(api_resp.status_code, 200)
        data = api_resp.get_json()
        self.assertIn("simulated_yield", data)
        self.assertIn("model_comparison", data)
        self.assertEqual(data["delta_temp_c"], 2.0)

        # Verify validation error on out-of-range delta
        bad_resp = self.client.post(
            "/api/what-if",
            json={
                "state": "Andhra Pradesh",
                "crop": "Rice",
                "season": "Kharif",
                "year": "2022",
                "area": "4.0",
                "delta_temp": 25.0,
                "delta_rain": 0.0,
            },
        )
        self.assertEqual(bad_resp.status_code, 400)
        self.assertIn("error", bad_resp.get_json())
        print("[Test] Climate What-If API and HTML panels verified.")


if __name__ == "__main__":
    unittest.main()
