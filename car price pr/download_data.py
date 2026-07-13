import urllib.request
import os

urls = [
    "https://raw.githubusercontent.com/Apaulgithub/oibsip_taskno3/main/car%20data.csv",
    "https://raw.githubusercontent.com/dsrscientist/dataset1/master/used_cars.csv",
    "https://raw.githubusercontent.com/dsrscientist/dataset1/master/car_data.csv",
]

out = os.path.join("car_price_prediction", "data", "car_data.csv")
os.makedirs(os.path.dirname(out), exist_ok=True)

for url in urls:
    try:
        print(f"Trying: {url}")
        urllib.request.urlretrieve(url, out)
        size = os.path.getsize(out)
        if size > 500:
            print(f"SUCCESS — saved to {out} ({size} bytes)")
            break
        else:
            print(f"File too small ({size} bytes), trying next...")
    except Exception as e:
        print(f"Failed: {e}")
