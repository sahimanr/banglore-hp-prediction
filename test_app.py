import unittest
import json
from app import app, LOCATIONS

class FlaskAppTestCase(unittest.TestCase):
    def setUp(self):
        self.app = app.test_client()
        self.app.testing = True

    def test_index_route(self):
        """Test GET / returns 200 and loads HTML page with locations."""
        response = self.app.get('/')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Bangalore', response.data)
        self.assertIn(b'Predict Price', response.data)


    def test_predict_route_valid_data(self):
        """Test POST /predict with valid location, sqft, bhk, bath."""
        test_location = LOCATIONS[0]
        payload = {
            'location': test_location,
            'total_sqft': 1500,
            'bhk': 3,
            'bath': 3
        }
        response = self.app.post(
            '/predict',
            data=json.dumps(payload),
            content_type='application/json'
        )
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertTrue(data['success'])
        self.assertIn('formatted_price', data)
        self.assertIn('price_per_sqft', data)
        self.assertGreater(data['prediction_lakhs'], 0)
        print(f"\n[TEST SUCCESS] Sample prediction for {test_location}: {data['prediction_lakhs']} Lakhs")


    def test_predict_route_invalid_location(self):
        """Test POST /predict with non-existent location returns 400 error."""
        payload = {
            'location': 'NonExistentCityArea123',
            'total_sqft': 1000,
            'bhk': 2,
            'bath': 2
        }
        response = self.app.post(
            '/predict',
            data=json.dumps(payload),
            content_type='application/json'
        )
        self.assertEqual(response.status_code, 400)
        data = json.loads(response.data)
        self.assertFalse(data['success'])
        self.assertIn('valid location', data['error'])

if __name__ == '__main__':
    unittest.main()
