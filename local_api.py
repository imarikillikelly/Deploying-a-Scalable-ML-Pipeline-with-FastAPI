import requests


BASE_URL = "http://127.0.0.1:8000"
SAMPLE_RECORD = {
    "age": 37,
    "workclass": "Private",
    "fnlgt": 178356,
    "education": "HS-grad",
    "education-num": 10,
    "marital-status": "Married-civ-spouse",
    "occupation": "Prof-specialty",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital-gain": 0,
    "capital-loss": 0,
    "hours-per-week": 40,
    "native-country": "United-States",
}


def main():
    greeting = requests.get(f"{BASE_URL}/", timeout=10)
    greeting.raise_for_status()
    print(f"GET / | Status Code: {greeting.status_code}")
    print(f"Message: {greeting.json()['message']}")

    prediction = requests.post(
        f"{BASE_URL}/data/", json=SAMPLE_RECORD, timeout=10
    )
    prediction.raise_for_status()
    print(f"POST /data/ | Status Code: {prediction.status_code}")
    print(f"Result: {prediction.json()['result']}")


if __name__ == "__main__":
    main()
