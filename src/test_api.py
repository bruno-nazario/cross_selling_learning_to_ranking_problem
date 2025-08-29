import requests

# Test health check
print("Testing health check")
response = requests.get('http://localhost:5000/health')
print(f"Status: {response.status_code}")
print(f"Response: {response.json()}")

# Test prediction
print("\nTesting prediction")
data = {
    "Gender": "Male",
    "Age": 44,
    "Driving_License": 1,
    "Region_Code": 28.0,
    "Previously_Insured": 0,
    "Vehicle_Age": "> 2 Years",
    "Vehicle_Damage": "Yes",
    "Annual_Premium": 40454.0,
    "Policy_Sales_Channel": 26.0,
    "Vintage": 217
}

response = requests.post('http://localhost:5000/predict',
                        headers={'Content-Type': 'application/json'},
                        json=data)

print(f"Status: {response.status_code}")
if response.status_code == 200:
    result = response.json()
    print(f"Score: {result[0]['score']:.4f}")
else:
    print(f"Error: {response.text}")
