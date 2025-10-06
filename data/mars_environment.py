import json

mars_data = {
    "atmospheric": {
        "CO2_percent": 95.0,
        "N2_percent": 2.8,
        "Ar_percent": 1.9,
        "pressure_mbar": 7.5,
        "source": "NASA_MAVEN_MRO"
    },
    "temperature": {
        "min_celsius": -140,
        "max_celsius": 21,
        "average_celsius": -60,
        "source": "NASA_Mars_Climate_Database"
    },
    "soil_chemistry": {
        "SiO2_percent": 46.7,
        "Al2O3_percent": 8.7,
        "FeO_percent": 15.1,
        "CaO_percent": 6.9,
        "MgO_percent": 7.96,
        "pH": 9.5,
        "perchlorate_present": True,
        "source": "NASA_MRO_Pathfinder"
    },
    "radiation": {
        "level": "high",
        "GCR": "present",
        "SPE": "periodic",
        "source": "NASA_RAD_MSL"
    }
}

with open('data/mars_environment.json', 'w') as f:
    json.dump(mars_data, f, indent=2)
    
print("✅ Mars environment data created!")
